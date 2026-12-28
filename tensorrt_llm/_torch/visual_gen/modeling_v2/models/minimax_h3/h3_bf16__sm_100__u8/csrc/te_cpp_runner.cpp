// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/ops/add.h>
#include <ATen/ops/addmm.h>
#include <ATen/ops/mm.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/extension.h>

#include <cublasLt.h>
#include <cuda.h>
#include <dlfcn.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3_te_cpp
{

namespace
{

constexpr int32_t kDLCudaDeviceType = 2;
constexpr uint8_t kDLBfloatCode = 4;
constexpr int32_t kTvmFfiNone = 0;
constexpr int32_t kTvmFfiInt = 1;
constexpr int32_t kTvmFfiFloat = 3;
constexpr int32_t kTvmFfiDLTensorPtr = 7;
constexpr int32_t kTvmFfiStaticObjectBegin = 64;
constexpr int64_t kCompactNormMaxElems = 2147483647LL;
constexpr char const* kFlashVarlenFwdSymbol
    = "_ZN5flash14mha_varlen_fwdERN2at6TensorERKS1_S4_RSt8optionalIS1_ES4_S4_S7_"
      "RS5_IS3_ES7_S7_iiffbbiifbS5_INS0_9GeneratorEE";
constexpr char const* kTeCppForwardNvtxMarker = "h3_te_cpp_runner_forward";

class ScopedNvtxRange
{
public:
    explicit ScopedNvtxRange(char const* name) noexcept
    {
        nvtxRangePushA(name);
    }

    ~ScopedNvtxRange() noexcept
    {
        nvtxRangePop();
    }

    ScopedNvtxRange(ScopedNvtxRange const&) = delete;
    ScopedNvtxRange& operator=(ScopedNvtxRange const&) = delete;
    ScopedNvtxRange(ScopedNvtxRange&&) = delete;
    ScopedNvtxRange& operator=(ScopedNvtxRange&&) = delete;
};

struct H3DLDevice
{
    int32_t device_type;
    int32_t device_id;
};

struct H3DLDataType
{
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
};

struct H3DLTensor
{
    void* data;
    H3DLDevice device;
    int32_t ndim;
    H3DLDataType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
};

struct H3TVMFFIAny
{
    int32_t type_index;
    uint32_t zero_padding;

    union
    {
        int64_t v_int64;
        double v_float64;
        void* v_ptr;
        uint64_t v_uint64;
    };
};

static_assert(sizeof(H3DLDevice) == 8, "H3DLDevice ABI mismatch");
static_assert(sizeof(H3DLDataType) == 4, "H3DLDataType ABI mismatch");
static_assert(sizeof(H3DLTensor) == 48, "H3DLTensor ABI mismatch");
static_assert(sizeof(H3TVMFFIAny) == 16, "H3TVMFFIAny ABI mismatch");
static_assert(offsetof(H3DLTensor, data) == 0, "H3DLTensor.data offset mismatch");
static_assert(offsetof(H3DLTensor, device) == 8, "H3DLTensor.device offset mismatch");
static_assert(offsetof(H3DLTensor, ndim) == 16, "H3DLTensor.ndim offset mismatch");
static_assert(offsetof(H3DLTensor, dtype) == 20, "H3DLTensor.dtype offset mismatch");
static_assert(offsetof(H3DLTensor, shape) == 24, "H3DLTensor.shape offset mismatch");
static_assert(offsetof(H3DLTensor, strides) == 32, "H3DLTensor.strides offset mismatch");
static_assert(offsetof(H3DLTensor, byte_offset) == 40, "H3DLTensor.byte_offset offset mismatch");

using TvmFunctionCallFn = int (*)(void*, H3TVMFFIAny*, int32_t, H3TVMFFIAny*);
using TvmEnvSetStreamFn = int (*)(int32_t, int32_t, void*, void**);
using TvmErrorMoveFn = void (*)(void**);
using TvmObjectDecRefFn = int (*)(void*);

using CuLaunchKernelExFn = CUresult (*)(CUlaunchConfig const*, CUfunction, void**, void**);
using CuLaunchKernelFn = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, CUstream, void**, void**);
using CuFuncSetAttributeFn = CUresult (*)(CUfunction, CUfunction_attribute, int);
using CuGetErrorStringFn = CUresult (*)(CUresult, char const**);

using FlashVarlenFwdFn = std::vector<at::Tensor> (*)(at::Tensor&, at::Tensor const&, at::Tensor const&,
    std::optional<at::Tensor>&, at::Tensor const&, at::Tensor const&, std::optional<at::Tensor>&,
    std::optional<const at::Tensor>&, std::optional<at::Tensor>&, std::optional<at::Tensor>&, int, int, float, float,
    bool, bool, int, int, float, bool, std::optional<at::Generator>);

constexpr size_t kCublasLtWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr int64_t kDefaultHeuristicBucketStep = 64;

using CublasLtCreateFn = cublasStatus_t (*)(cublasLtHandle_t*);
using CublasLtDestroyFn = cublasStatus_t (*)(cublasLtHandle_t);
using CublasLtMatmulDescCreateFn = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
using CublasLtMatmulDescDestroyFn = cublasStatus_t (*)(cublasLtMatmulDesc_t);
using CublasLtMatmulDescSetAttrFn
    = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, void const*, size_t);
using CublasLtMatrixLayoutCreateFn
    = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
using CublasLtMatrixLayoutDestroyFn = cublasStatus_t (*)(cublasLtMatrixLayout_t);
using CublasLtMatmulPrefCreateFn = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
using CublasLtMatmulPrefDestroyFn = cublasStatus_t (*)(cublasLtMatmulPreference_t);
using CublasLtMatmulPrefSetAttrFn
    = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, void const*, size_t);
using CublasLtAlgoGetHeuristicFn = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
    cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int,
    cublasLtMatmulHeuristicResult_t*, int*);
using CublasLtAlgoCheckFn
    = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulAlgo_t const*, cublasLtMatmulHeuristicResult_t*);
using CublasLtMatmulFn = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, void const*, void const*,
    cublasLtMatrixLayout_t, void const*, cublasLtMatrixLayout_t, void const*, void const*, cublasLtMatrixLayout_t,
    void*, cublasLtMatrixLayout_t, cublasLtMatmulAlgo_t const*, void*, size_t, cudaStream_t);

struct CublasLtApi
{
    CublasLtCreateFn create = nullptr;
    CublasLtDestroyFn destroy = nullptr;
    CublasLtMatmulDescCreateFn matmul_desc_create = nullptr;
    CublasLtMatmulDescDestroyFn matmul_desc_destroy = nullptr;
    CublasLtMatmulDescSetAttrFn matmul_desc_set_attr = nullptr;
    CublasLtMatrixLayoutCreateFn matrix_layout_create = nullptr;
    CublasLtMatrixLayoutDestroyFn matrix_layout_destroy = nullptr;
    CublasLtMatmulPrefCreateFn matmul_pref_create = nullptr;
    CublasLtMatmulPrefDestroyFn matmul_pref_destroy = nullptr;
    CublasLtMatmulPrefSetAttrFn matmul_pref_set_attr = nullptr;
    CublasLtAlgoGetHeuristicFn algo_get_heuristic = nullptr;
    CublasLtAlgoCheckFn algo_check = nullptr;
    CublasLtMatmulFn matmul = nullptr;

    bool resolve_from_handle(void* lib_handle)
    {
        create = reinterpret_cast<CublasLtCreateFn>(dlsym(lib_handle, "cublasLtCreate"));
        destroy = reinterpret_cast<CublasLtDestroyFn>(dlsym(lib_handle, "cublasLtDestroy"));
        matmul_desc_create
            = reinterpret_cast<CublasLtMatmulDescCreateFn>(dlsym(lib_handle, "cublasLtMatmulDescCreate"));
        matmul_desc_destroy
            = reinterpret_cast<CublasLtMatmulDescDestroyFn>(dlsym(lib_handle, "cublasLtMatmulDescDestroy"));
        matmul_desc_set_attr
            = reinterpret_cast<CublasLtMatmulDescSetAttrFn>(dlsym(lib_handle, "cublasLtMatmulDescSetAttribute"));
        matrix_layout_create
            = reinterpret_cast<CublasLtMatrixLayoutCreateFn>(dlsym(lib_handle, "cublasLtMatrixLayoutCreate"));
        matrix_layout_destroy
            = reinterpret_cast<CublasLtMatrixLayoutDestroyFn>(dlsym(lib_handle, "cublasLtMatrixLayoutDestroy"));
        matmul_pref_create
            = reinterpret_cast<CublasLtMatmulPrefCreateFn>(dlsym(lib_handle, "cublasLtMatmulPreferenceCreate"));
        matmul_pref_destroy
            = reinterpret_cast<CublasLtMatmulPrefDestroyFn>(dlsym(lib_handle, "cublasLtMatmulPreferenceDestroy"));
        matmul_pref_set_attr
            = reinterpret_cast<CublasLtMatmulPrefSetAttrFn>(dlsym(lib_handle, "cublasLtMatmulPreferenceSetAttribute"));
        algo_get_heuristic
            = reinterpret_cast<CublasLtAlgoGetHeuristicFn>(dlsym(lib_handle, "cublasLtMatmulAlgoGetHeuristic"));
        algo_check = reinterpret_cast<CublasLtAlgoCheckFn>(dlsym(lib_handle, "cublasLtMatmulAlgoCheck"));
        matmul = reinterpret_cast<CublasLtMatmulFn>(dlsym(lib_handle, "cublasLtMatmul"));
        return create != nullptr && destroy != nullptr && matmul_desc_create != nullptr
            && matmul_desc_destroy != nullptr && matmul_desc_set_attr != nullptr && matrix_layout_create != nullptr
            && matrix_layout_destroy != nullptr && matmul_pref_create != nullptr && matmul_pref_destroy != nullptr
            && matmul_pref_set_attr != nullptr && algo_get_heuristic != nullptr && algo_check != nullptr
            && matmul != nullptr;
    }

    bool load()
    {
        static constexpr char const* kCandidates[3] = {
            "libcublasLt.so.13",
            "libcublasLt.so.12",
            "libcublasLt.so",
        };
        for (char const* lib_name : kCandidates)
        {
            void* loaded = dlopen(lib_name, RTLD_NOLOAD | RTLD_LAZY);
            if (loaded != nullptr && resolve_from_handle(loaded))
            {
                return true;
            }
        }
        if (resolve_from_handle(RTLD_DEFAULT))
        {
            return true;
        }
        for (char const* lib_name : kCandidates)
        {
            void* opened = dlopen(lib_name, RTLD_LAZY);
            if (opened != nullptr && resolve_from_handle(opened))
            {
                return true;
            }
        }
        return false;
    }
};

struct GemmAlgoKey
{
    int64_t m_bucket;
    int64_t out_cols;
    int64_t in_cols;
    bool out_fp32;
    bool has_bias;
    bool trans_a;

    bool operator==(GemmAlgoKey const& other) const
    {
        return m_bucket == other.m_bucket && out_cols == other.out_cols && in_cols == other.in_cols
            && out_fp32 == other.out_fp32 && has_bias == other.has_bias && trans_a == other.trans_a;
    }
};

struct GemmAlgoKeyHash
{
    size_t operator()(GemmAlgoKey const& key) const
    {
        size_t acc = std::hash<int64_t>{}(key.m_bucket);
        acc ^= std::hash<int64_t>{}(key.out_cols) + 0x9e3779b97f4a7c15ULL + (acc << 6) + (acc >> 2);
        acc ^= std::hash<int64_t>{}(key.in_cols) + 0x9e3779b97f4a7c15ULL + (acc << 6) + (acc >> 2);
        int flags = (key.out_fp32 ? 1 : 0) | (key.has_bias ? 2 : 0) | (key.trans_a ? 4 : 0);
        acc ^= std::hash<int>{}(flags) + 0x9e3779b97f4a7c15ULL + (acc << 6) + (acc >> 2);
        return acc;
    }
};

struct ExactMCheckKey
{
    int64_t exact_m;
    GemmAlgoKey bucket_key;

    bool operator==(ExactMCheckKey const& other) const
    {
        return exact_m == other.exact_m && bucket_key == other.bucket_key;
    }
};

struct ExactMCheckKeyHash
{
    size_t operator()(ExactMCheckKey const& key) const
    {
        size_t acc = std::hash<int64_t>{}(key.exact_m);
        acc ^= GemmAlgoKeyHash{}(key.bucket_key) + 0x9e3779b97f4a7c15ULL + (acc << 6) + (acc >> 2);
        return acc;
    }
};

struct CachedGemmAlgo
{
    cublasLtMatmulAlgo_t algo{};
    size_t workspace_size = 0;
    bool valid = false;
};

struct CublasLtDescGuard
{
    CublasLtApi const* api = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t mat_a = nullptr;
    cublasLtMatrixLayout_t mat_b = nullptr;
    cublasLtMatrixLayout_t mat_c = nullptr;
    cublasLtMatrixLayout_t mat_d = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    ~CublasLtDescGuard()
    {
        if (api == nullptr)
        {
            return;
        }
        if (pref != nullptr)
        {
            api->matmul_pref_destroy(pref);
        }
        if (mat_d != nullptr)
        {
            api->matrix_layout_destroy(mat_d);
        }
        if (mat_c != nullptr)
        {
            api->matrix_layout_destroy(mat_c);
        }
        if (mat_b != nullptr)
        {
            api->matrix_layout_destroy(mat_b);
        }
        if (mat_a != nullptr)
        {
            api->matrix_layout_destroy(mat_a);
        }
        if (desc != nullptr)
        {
            api->matmul_desc_destroy(desc);
        }
    }
};

inline bool parse_env_bool(char const* env_name, bool default_value)
{
    char const* raw = std::getenv(env_name);
    if (raw == nullptr || raw[0] == '\0')
    {
        return default_value;
    }
    std::string lowered;
    for (char const* cursor = raw; *cursor != '\0'; ++cursor)
    {
        if (!std::isspace(static_cast<unsigned char>(*cursor)))
        {
            lowered.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*cursor))));
        }
    }
    if (lowered.empty())
    {
        return default_value;
    }
    return lowered != "0" && lowered != "false" && lowered != "no" && lowered != "off";
}

inline int64_t parse_env_int64(char const* env_name, int64_t default_value)
{
    char const* raw = std::getenv(env_name);
    if (raw == nullptr || raw[0] == '\0')
    {
        return default_value;
    }
    char* end_ptr = nullptr;
    long long parsed = std::strtoll(raw, &end_ptr, 10);
    if (end_ptr == raw)
    {
        return default_value;
    }
    return parsed < 0 ? 0 : static_cast<int64_t>(parsed);
}

inline int64_t compute_bucket_m(int64_t rows_m, int64_t step)
{
    if (step <= 1)
    {
        return rows_m;
    }
    return ((rows_m + step - 1) / step) * step;
}

inline bool detect_weight_t_trans_a(at::Tensor const& weight_t, int64_t in_cols, int64_t out_cols, bool& trans_a_out)
{
    if (weight_t.dim() != 2 || weight_t.size(0) != in_cols || weight_t.size(1) != out_cols)
    {
        return false;
    }
    if (weight_t.stride(0) == 1 && (out_cols == 1 || weight_t.stride(1) == in_cols))
    {
        trans_a_out = true;
        return true;
    }
    if (weight_t.stride(1) == 1 && (in_cols == 1 || weight_t.stride(0) == out_cols))
    {
        trans_a_out = false;
        return true;
    }
    return false;
}

void* open_loaded_or_lazy(std::string const& library_path, char const* label)
{
    if (library_path.empty())
    {
        return RTLD_DEFAULT;
    }
    void* handle = dlopen(library_path.c_str(), RTLD_NOLOAD | RTLD_LAZY);
    if (handle == nullptr)
    {
        handle = dlopen(library_path.c_str(), RTLD_LAZY);
    }
    if (handle == nullptr)
    {
        char const* err = dlerror();
        throw std::runtime_error(std::string("Failed to open ") + label + " ('" + library_path
            + "'): " + (err != nullptr ? err : "unknown dlopen error"));
    }
    return handle;
}

template <typename FnPtr>
FnPtr resolve_symbol_required(void* handle, char const* sym_name, char const* label)
{
    dlerror();
    void* raw_sym = dlsym(handle, sym_name);
    char const* err = dlerror();
    if (raw_sym == nullptr || err != nullptr)
    {
        throw std::runtime_error(std::string("Failed to resolve symbol '") + sym_name + "' from " + label + ": "
            + (err != nullptr ? err : "null symbol"));
    }
    return reinterpret_cast<FnPtr>(raw_sym);
}

template <typename FnPtr>
FnPtr resolve_symbol_optional(void* handle, char const* sym_name)
{
    dlerror();
    void* raw_sym = dlsym(handle, sym_name);
    return reinterpret_cast<FnPtr>(raw_sym);
}

struct TVMFFIStreamGuard
{
    TvmEnvSetStreamFn set_stream_fn = nullptr;
    int32_t device_id = 0;
    void* previous_stream = nullptr;
    bool active = false;

    TVMFFIStreamGuard(TvmEnvSetStreamFn fn, int32_t dev_id, void* new_stream)
        : set_stream_fn(fn)
        , device_id(dev_id)
    {
        if (set_stream_fn != nullptr)
        {
            int rc = set_stream_fn(kDLCudaDeviceType, device_id, new_stream, &previous_stream);
            TORCH_CHECK(rc == 0, "TVMFFIEnvSetStream failed with error code ", rc);
            active = true;
        }
    }

    ~TVMFFIStreamGuard()
    {
        if (active && set_stream_fn != nullptr)
        {
            set_stream_fn(kDLCudaDeviceType, device_id, previous_stream, nullptr);
        }
    }

    TVMFFIStreamGuard(TVMFFIStreamGuard const&) = delete;
    TVMFFIStreamGuard& operator=(TVMFFIStreamGuard const&) = delete;
};

H3TVMFFIAny make_dltensor_any(H3DLTensor* dl_tensor)
{
    H3TVMFFIAny any{};
    any.type_index = kTvmFfiDLTensorPtr;
    any.zero_padding = 0;
    any.v_ptr = dl_tensor;
    return any;
}

H3TVMFFIAny make_int64_any(int64_t value)
{
    H3TVMFFIAny any{};
    any.type_index = kTvmFfiInt;
    any.zero_padding = 0;
    any.v_int64 = value;
    return any;
}

H3TVMFFIAny make_float64_any(double value)
{
    H3TVMFFIAny any{};
    any.type_index = kTvmFfiFloat;
    any.zero_padding = 0;
    any.v_float64 = value;
    return any;
}

H3DLTensor make_bf16_dltensor(void* data_ptr, int32_t device_id, int32_t ndim, int64_t* shape_ptr, int64_t* strides_ptr)
{
    H3DLTensor tensor{};
    tensor.data = data_ptr;
    tensor.device = H3DLDevice{kDLCudaDeviceType, device_id};
    tensor.ndim = ndim;
    tensor.dtype = H3DLDataType{kDLBfloatCode, 16, 1};
    tensor.shape = shape_ptr;
    tensor.strides = strides_ptr;
    tensor.byte_offset = 0;
    return tensor;
}

void check_bf16_cuda_contiguous(at::Tensor const& tensor, int32_t device_index, char const* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(tensor.is_cuda(), name, " must be on CUDA");
    TORCH_CHECK(tensor.device().index() == device_index, name, " device index mismatch: expected ", device_index,
        ", got ", tensor.device().index());
    TORCH_CHECK(tensor.scalar_type() == at::kBFloat16, name, " must be bfloat16");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_weight_t(
    at::Tensor const& weight_t, int64_t expected_in, int64_t expected_out, int32_t device_index, char const* name)
{
    TORCH_CHECK(weight_t.defined(), name, " must be defined");
    TORCH_CHECK(weight_t.is_cuda(), name, " must be on CUDA");
    TORCH_CHECK(weight_t.device().index() == device_index, name, " device index mismatch");
    TORCH_CHECK(weight_t.scalar_type() == at::kBFloat16, name, " must be bfloat16");
    TORCH_CHECK(weight_t.dim() == 2 && weight_t.size(0) == expected_in && weight_t.size(1) == expected_out, name,
        " expected shape (", expected_in, ", ", expected_out, "), got (", weight_t.size(0), ", ", weight_t.size(1),
        ")");
}

} // namespace

struct TritonKernelSpec
{
    CUfunction func = nullptr;
    int num_warps = 4;
    int num_ctas = 1;
    int shared_memory = 0;
    int launch_cooperative_grid = 0;
    int launch_pdl = 0;
    CUdeviceptr global_scratch = 0;
    CUdeviceptr profile_scratch = 0;
    bool has_scale_arg = false;
    bool stride_is_i64 = false;
    bool width_is_i64 = false;
};

struct LayerWeights
{
    at::Tensor qkv_weight_t;
    std::optional<at::Tensor> qkv_bias;
    at::Tensor o_weight_t;
    std::optional<at::Tensor> o_bias_bf16;
    std::optional<at::Tensor> o_bias_fp32;
    at::Tensor gate_up_weight_t;
    std::optional<at::Tensor> gate_up_bias;
    at::Tensor down_weight_t;
    std::optional<at::Tensor> down_bias_bf16;
    std::optional<at::Tensor> down_bias_fp32;
    at::Tensor input_norm;
    at::Tensor q_norm;
    at::Tensor k_norm;
    at::Tensor post_attn_norm;
    double eps = 1e-6;
};

class TextEncoderRunner
{
public:
    TextEncoderRunner(int64_t hidden_size, int64_t num_heads_q, int64_t num_heads_kv, int64_t head_dim,
        int64_t local_ffn, float softmax_scale, bool fp32_partials, bool strided_qkv, int32_t device_index,
        std::string const& pg_name, std::string const& tvm_ffi_so_path, std::string const& flash_attn_so_path,
        uint64_t rmsnorm_handle, uint64_t fused_add_rmsnorm_handle, uint64_t qk_rope_func, int qk_rope_num_warps,
        int qk_rope_num_ctas, int qk_rope_shared_mem, int qk_rope_coop, int qk_rope_pdl,
        uint64_t qk_rope_global_scratch, uint64_t qk_rope_profile_scratch, uint64_t swiglu_func, int swiglu_num_warps,
        int swiglu_num_ctas, int swiglu_shared_mem, int swiglu_coop, int swiglu_pdl, uint64_t swiglu_global_scratch,
        uint64_t swiglu_profile_scratch, bool swiglu_has_scale_arg, bool swiglu_stride_is_i64, bool swiglu_width_is_i64,
        bool attn_replicated = false)
        : hidden_size_(hidden_size)
        , num_heads_q_(num_heads_q)
        , num_heads_kv_(num_heads_kv)
        , head_dim_(head_dim)
        , q_width_(num_heads_q * head_dim)
        , kv_width_(num_heads_kv * head_dim)
        , qkv_width_(num_heads_q * head_dim + 2 * num_heads_kv * head_dim)
        , local_ffn_(local_ffn)
        , softmax_scale_(softmax_scale)
        , fp32_partials_(fp32_partials)
        , strided_qkv_(strided_qkv)
        , attn_replicated_(attn_replicated)
        , device_index_(device_index)
        , pg_name_(pg_name)
        , rmsnorm_handle_(reinterpret_cast<void*>(rmsnorm_handle))
        , fused_add_rmsnorm_handle_(reinterpret_cast<void*>(fused_add_rmsnorm_handle))
    {
        TORCH_CHECK(hidden_size_ > 0, "hidden_size must be positive");
        TORCH_CHECK(num_heads_q_ > 0 && num_heads_kv_ > 0, "head counts must be positive");
        TORCH_CHECK(head_dim_ > 0 && local_ffn_ > 0, "head_dim and local_ffn must be positive");
        TORCH_CHECK(rmsnorm_handle_ != nullptr, "rmsnorm TVM-FFI handle must be non-null");
        TORCH_CHECK(fused_add_rmsnorm_handle_ != nullptr, "fused_add_rmsnorm TVM-FFI handle must be non-null");

        qk_rope_spec_.func = reinterpret_cast<CUfunction>(qk_rope_func);
        qk_rope_spec_.num_warps = qk_rope_num_warps;
        qk_rope_spec_.num_ctas = qk_rope_num_ctas;
        qk_rope_spec_.shared_memory = qk_rope_shared_mem;
        qk_rope_spec_.launch_cooperative_grid = qk_rope_coop;
        qk_rope_spec_.launch_pdl = qk_rope_pdl;
        qk_rope_spec_.global_scratch = static_cast<CUdeviceptr>(qk_rope_global_scratch);
        qk_rope_spec_.profile_scratch = static_cast<CUdeviceptr>(qk_rope_profile_scratch);

        swiglu_spec_.func = reinterpret_cast<CUfunction>(swiglu_func);
        swiglu_spec_.num_warps = swiglu_num_warps;
        swiglu_spec_.num_ctas = swiglu_num_ctas;
        swiglu_spec_.shared_memory = swiglu_shared_mem;
        swiglu_spec_.launch_cooperative_grid = swiglu_coop;
        swiglu_spec_.launch_pdl = swiglu_pdl;
        swiglu_spec_.global_scratch = static_cast<CUdeviceptr>(swiglu_global_scratch);
        swiglu_spec_.profile_scratch = static_cast<CUdeviceptr>(swiglu_profile_scratch);
        swiglu_spec_.has_scale_arg = swiglu_has_scale_arg;
        swiglu_spec_.stride_is_i64 = swiglu_stride_is_i64;
        swiglu_spec_.width_is_i64 = swiglu_width_is_i64;

        TORCH_CHECK(qk_rope_spec_.func != nullptr, "qk_rope CUfunction must be non-null");
        TORCH_CHECK(swiglu_spec_.func != nullptr, "swiglu CUfunction must be non-null");
        TORCH_CHECK(qk_rope_spec_.num_warps > 0 && qk_rope_spec_.num_ctas >= 1, "Invalid qk_rope launch geometry");
        TORCH_CHECK(swiglu_spec_.num_warps > 0 && swiglu_spec_.num_ctas >= 1, "Invalid swiglu launch geometry");

        void* cuda_lib = open_loaded_or_lazy("libcuda.so.1", "CUDA driver (libcuda.so.1)");
        cu_launch_kernel_ex_ = resolve_symbol_optional<CuLaunchKernelExFn>(cuda_lib, "cuLaunchKernelEx");
        cu_launch_kernel_ = resolve_symbol_optional<CuLaunchKernelFn>(cuda_lib, "cuLaunchKernel");
        cu_func_set_attribute_ = resolve_symbol_optional<CuFuncSetAttributeFn>(cuda_lib, "cuFuncSetAttribute");
        cu_get_error_string_ = resolve_symbol_optional<CuGetErrorStringFn>(cuda_lib, "cuGetErrorString");
        TORCH_CHECK(cu_launch_kernel_ex_ != nullptr || cu_launch_kernel_ != nullptr,
            "Neither cuLaunchKernelEx nor cuLaunchKernel could be resolved from libcuda.so.1");

        void* tvm_lib = open_loaded_or_lazy(tvm_ffi_so_path, "libtvm_ffi.so");
        tvm_function_call_ = resolve_symbol_required<TvmFunctionCallFn>(tvm_lib, "TVMFFIFunctionCall", "libtvm_ffi.so");
        tvm_env_set_stream_
            = resolve_symbol_required<TvmEnvSetStreamFn>(tvm_lib, "TVMFFIEnvSetStream", "libtvm_ffi.so");
        tvm_error_move_ = resolve_symbol_optional<TvmErrorMoveFn>(tvm_lib, "TVMFFIErrorMoveFromRaised");
        tvm_object_decref_ = resolve_symbol_optional<TvmObjectDecRefFn>(tvm_lib, "TVMFFIObjectDecRef");

        void* flash_lib = open_loaded_or_lazy(flash_attn_so_path, "flash_attn_2_cuda");
        flash_varlen_fwd_
            = resolve_symbol_required<FlashVarlenFwdFn>(flash_lib, kFlashVarlenFwdSymbol, "flash_attn_2_cuda");

        if (!pg_name_.empty())
        {
            pg_ = c10d::resolve_process_group(pg_name_);
            TORCH_CHECK(pg_ != nullptr, "Failed to resolve c10d ProcessGroup '", pg_name_, "' from GroupRegistry");
        }
        else
        {
            TORCH_CHECK(!fp32_partials_, "fp32_partials requires a configured c10d ProcessGroup");
        }

        ar_opts_.reduceOp = c10d::ReduceOp::SUM;
        ar_opts_.asyncOp = false;

        configure_cluster_attribute(qk_rope_spec_);
        configure_cluster_attribute(swiglu_spec_);

        cublaslt_enabled_ = parse_env_bool("H3_TE_CUBLASLT", true);
        gemm_m_bucket_ = parse_env_int64("H3_TE_GEMM_M_BUCKET", 0);
        if (cublaslt_enabled_ && cublaslt_api_.load())
        {
            c10::cuda::CUDAGuard device_guard(c10::Device(c10::DeviceType::CUDA, device_index_));
            if (cublaslt_api_.create(&cublaslt_handle_) != CUBLAS_STATUS_SUCCESS)
            {
                cublaslt_handle_ = nullptr;
                cublaslt_enabled_ = false;
            }
        }
        else
        {
            cublaslt_enabled_ = false;
        }
    }

    ~TextEncoderRunner()
    {
        if (cublaslt_handle_ != nullptr && cublaslt_api_.destroy != nullptr)
        {
            cublaslt_api_.destroy(cublaslt_handle_);
            cublaslt_handle_ = nullptr;
        }
    }

    void add_layer(at::Tensor const& qkv_weight_t, std::optional<at::Tensor> const& qkv_bias,
        at::Tensor const& o_weight_t, std::optional<at::Tensor> const& o_bias_bf16,
        std::optional<at::Tensor> const& o_bias_fp32, at::Tensor const& gate_up_weight_t,
        std::optional<at::Tensor> const& gate_up_bias, at::Tensor const& down_weight_t,
        std::optional<at::Tensor> const& down_bias_bf16, std::optional<at::Tensor> const& down_bias_fp32,
        at::Tensor const& input_norm, at::Tensor const& q_norm, at::Tensor const& k_norm,
        at::Tensor const& post_attn_norm, double eps)
    {
        check_weight_t(qkv_weight_t, hidden_size_, qkv_width_, device_index_, "qkv_weight_t");
        check_weight_t(o_weight_t, q_width_, hidden_size_, device_index_, "o_weight_t");
        check_weight_t(gate_up_weight_t, hidden_size_, 2 * local_ffn_, device_index_, "gate_up_weight_t");
        check_weight_t(down_weight_t, local_ffn_, hidden_size_, device_index_, "down_weight_t");
        check_bf16_cuda_contiguous(input_norm, device_index_, "input_norm");
        check_bf16_cuda_contiguous(q_norm, device_index_, "q_norm");
        check_bf16_cuda_contiguous(k_norm, device_index_, "k_norm");
        check_bf16_cuda_contiguous(post_attn_norm, device_index_, "post_attn_norm");
        TORCH_CHECK(input_norm.dim() == 1 && input_norm.size(0) == hidden_size_, "input_norm shape mismatch");
        TORCH_CHECK(q_norm.dim() == 1 && q_norm.size(0) == head_dim_, "q_norm shape mismatch");
        TORCH_CHECK(k_norm.dim() == 1 && k_norm.size(0) == head_dim_, "k_norm shape mismatch");
        TORCH_CHECK(
            post_attn_norm.dim() == 1 && post_attn_norm.size(0) == hidden_size_, "post_attn_norm shape mismatch");

        LayerWeights layer;
        layer.qkv_weight_t = qkv_weight_t;
        layer.qkv_bias = qkv_bias;
        layer.o_weight_t = o_weight_t;
        layer.o_bias_bf16 = o_bias_bf16;
        layer.o_bias_fp32 = o_bias_fp32;
        layer.gate_up_weight_t = gate_up_weight_t;
        layer.gate_up_bias = gate_up_bias;
        layer.down_weight_t = down_weight_t;
        layer.down_bias_bf16 = down_bias_bf16;
        layer.down_bias_fp32 = down_bias_fp32;
        layer.input_norm = input_norm;
        layer.q_norm = q_norm;
        layer.k_norm = k_norm;
        layer.post_attn_norm = post_attn_norm;
        layer.eps = eps;
        layers_.push_back(std::move(layer));
    }

    void set_strided_qkv(bool enabled)
    {
        strided_qkv_ = enabled;
    }

    bool strided_qkv() const
    {
        return strided_qkv_;
    }

    bool attn_replicated() const
    {
        return attn_replicated_;
    }

    int64_t last_call_allreduce_count() const
    {
        return last_call_allreduce_count_;
    }

    size_t num_layers() const
    {
        return layers_.size();
    }

    int64_t workspace_capacity() const
    {
        return workspace_capacity_;
    }

    int64_t calls_count() const
    {
        return calls_count_;
    }

    std::string dispatch_marker() const
    {
        return std::string(kTeCppForwardNvtxMarker);
    }

    bool cublaslt_enabled() const
    {
        return cublaslt_enabled_;
    }

    int64_t gemm_m_bucket() const
    {
        return gemm_m_bucket_;
    }

    int64_t cublaslt_hits() const
    {
        return cublaslt_hits_;
    }

    int64_t cublaslt_fallbacks() const
    {
        return cublaslt_fallbacks_;
    }

    int64_t cublaslt_cached_algos() const
    {
        return static_cast<int64_t>(algo_cache_.size());
    }

    void reset_workspaces()
    {
        workspace_capacity_ = 0;
        residual_buf_ = at::Tensor();
        hidden_buf_ = at::Tensor();
        qkv_buf_ = at::Tensor();
        attn_out_buf_ = at::Tensor();
        gate_up_buf_ = at::Tensor();
        swiglu_buf_ = at::Tensor();
        partial_fp32_buf_ = at::Tensor();
        q_contig_buf_ = at::Tensor();
        k_contig_buf_ = at::Tensor();
        v_contig_buf_ = at::Tensor();
        cublaslt_workspace_ = at::Tensor();
    }

    std::vector<int64_t> warmup_gemm_buckets(std::vector<int64_t> const& buckets)
    {
        std::vector<int64_t> warmed;
        if (layers_.empty() || !cublaslt_enabled_ || cublaslt_handle_ == nullptr)
        {
            return warmed;
        }
        int64_t max_bucket = 0;
        for (int64_t bucket_val : buckets)
        {
            if (bucket_val > max_bucket)
            {
                max_bucket = bucket_val;
            }
        }
        if (max_bucket <= 0)
        {
            return warmed;
        }

        py::gil_scoped_release release_gil;
        c10::cuda::CUDAGuard device_guard(c10::Device(c10::DeviceType::CUDA, device_index_));
        c10::InferenceMode infer_guard;
        cudaStream_t cuda_stream = c10::cuda::getCurrentCUDAStream(device_index_).stream();

        const at::TensorOptions bf16_opts = layers_[0].qkv_weight_t.options().dtype(at::kBFloat16);
        ensure_workspaces(max_bucket, bf16_opts);
        ensure_cublaslt_workspace(bf16_opts);

        hidden_buf_.narrow(0, 0, max_bucket).zero_();
        attn_out_buf_.narrow(0, 0, max_bucket).zero_();
        swiglu_buf_.narrow(0, 0, max_bucket).zero_();

        struct WarmupSpec
        {
            at::Tensor const* input_buf;
            at::Tensor const* weight_t;
            std::optional<at::Tensor> const* bias_opt;
            at::Tensor* out_buf;
            int64_t in_cols;
            int64_t out_cols;
            bool out_fp32;
            bool trans_a;
        };

        at::Tensor attn_2d_full = attn_out_buf_.view({workspace_capacity_, q_width_});
        std::vector<WarmupSpec> unique_specs;
        auto maybe_register_spec
            = [&](at::Tensor const* input_buf, at::Tensor const* weight_t, std::optional<at::Tensor> const* bias_opt,
                  at::Tensor* out_buf, int64_t in_cols, int64_t out_cols, bool out_fp32)
        {
            bool trans_a = false;
            if (!detect_weight_t_trans_a(*weight_t, in_cols, out_cols, trans_a))
            {
                return;
            }
            const bool has_bias = bias_opt != nullptr && bias_opt->has_value() && (*bias_opt)->defined();
            for (const WarmupSpec& existing : unique_specs)
            {
                const bool existing_bias
                    = existing.bias_opt != nullptr && existing.bias_opt->has_value() && (*existing.bias_opt)->defined();
                if (existing.in_cols == in_cols && existing.out_cols == out_cols && existing.out_fp32 == out_fp32
                    && existing_bias == has_bias && existing.trans_a == trans_a)
                {
                    return;
                }
            }
            unique_specs.push_back(
                WarmupSpec{input_buf, weight_t, bias_opt, out_buf, in_cols, out_cols, out_fp32, trans_a});
        };

        for (LayerWeights const& layer : layers_)
        {
            maybe_register_spec(
                &hidden_buf_, &layer.qkv_weight_t, &layer.qkv_bias, &qkv_buf_, hidden_size_, qkv_width_, false);
            bool const o_proj_fp32 = fp32_partials_ && !attn_replicated_;
            maybe_register_spec(&attn_2d_full, &layer.o_weight_t, o_proj_fp32 ? &layer.o_bias_fp32 : &layer.o_bias_bf16,
                o_proj_fp32 ? &partial_fp32_buf_ : &hidden_buf_, q_width_, hidden_size_, o_proj_fp32);
            maybe_register_spec(&swiglu_buf_, &layer.down_weight_t,
                fp32_partials_ ? &layer.down_bias_fp32 : &layer.down_bias_bf16,
                fp32_partials_ ? &partial_fp32_buf_ : &hidden_buf_, local_ffn_, hidden_size_, fp32_partials_);
            maybe_register_spec(&hidden_buf_, &layer.gate_up_weight_t, &layer.gate_up_bias, &gate_up_buf_, hidden_size_,
                2 * local_ffn_, false);
        }

        const int64_t bucket_step = gemm_m_bucket_ > 0 ? gemm_m_bucket_ : kDefaultHeuristicBucketStep;
        for (int64_t raw_bucket : buckets)
        {
            if (raw_bucket <= 0)
            {
                continue;
            }
            const int64_t bucket_m = compute_bucket_m(raw_bucket, bucket_step);
            if (bucket_m > workspace_capacity_)
            {
                continue;
            }
            bool any_warmed = false;
            for (WarmupSpec const& spec : unique_specs)
            {
                bool const has_bias
                    = spec.bias_opt != nullptr && spec.bias_opt->has_value() && (*spec.bias_opt)->defined();
                void const* bias_ptr = has_bias ? (*spec.bias_opt)->data_ptr() : nullptr;
                GemmAlgoKey key{bucket_m, spec.out_cols, spec.in_cols, spec.out_fp32, has_bias, spec.trans_a};
                CachedGemmAlgo const& cached = find_or_query_bucket_algo(key, bias_ptr);
                if (!cached.valid && has_bias && spec.out_fp32)
                {
                    GemmAlgoKey no_bias_key{bucket_m, spec.out_cols, spec.in_cols, spec.out_fp32, false, spec.trans_a};
                    CachedGemmAlgo const& fallback_cached = find_or_query_bucket_algo(no_bias_key, nullptr);
                    if (fallback_cached.valid)
                    {
                        at::Tensor in_slice = spec.input_buf->narrow(0, 0, bucket_m);
                        at::Tensor out_slice = spec.out_buf->narrow(0, 0, bucket_m);
                        if (execute_cublaslt_with_algo(in_slice, *spec.weight_t, nullptr, out_slice, no_bias_key,
                                fallback_cached, cuda_stream))
                        {
                            any_warmed = true;
                        }
                    }
                    continue;
                }
                if (cached.valid)
                {
                    at::Tensor in_slice = spec.input_buf->narrow(0, 0, bucket_m);
                    at::Tensor out_slice = spec.out_buf->narrow(0, 0, bucket_m);
                    if (execute_cublaslt_with_algo(
                            in_slice, *spec.weight_t, bias_ptr, out_slice, key, cached, cuda_stream))
                    {
                        any_warmed = true;
                    }
                }
            }
            if (any_warmed)
            {
                warmed.push_back(bucket_m);
            }
        }
        return warmed;
    }

    at::Tensor forward(at::Tensor const& input_hidden, at::Tensor const& positions, at::Tensor const& offsets)
    {
        TORCH_CHECK(input_hidden.is_cuda() && input_hidden.device().index() == device_index_,
            "input_hidden must reside on CUDA device ", device_index_);
        TORCH_CHECK(input_hidden.scalar_type() == at::kBFloat16 && input_hidden.dim() == 2
                && input_hidden.size(1) == hidden_size_,
            "input_hidden must be 2D BF16 with hidden_size=", hidden_size_);
        const int64_t seq_len = input_hidden.size(0);
        TORCH_CHECK(positions.is_cuda() && positions.device().index() == device_index_
                && positions.scalar_type() == at::kInt && positions.is_contiguous() && positions.dim() == 1
                && positions.size(0) == seq_len,
            "positions must be contiguous CUDA int32 of length seq_len");
        TORCH_CHECK(offsets.is_cuda() && offsets.device().index() == device_index_ && offsets.scalar_type() == at::kInt
                && offsets.is_contiguous() && offsets.dim() == 1 && offsets.size(0) == 2,
            "offsets must be contiguous CUDA int32 of shape (2,)");
        TORCH_CHECK(seq_len <= kCompactNormMaxElems / hidden_size_,
            "seq_len * hidden_size exceeds FlashInfer compact norm int32 limit");

        if (seq_len == 0)
        {
            return at::empty({0, hidden_size_}, input_hidden.options());
        }
        if (layers_.empty())
        {
            return input_hidden.clone();
        }

        py::gil_scoped_release release_gil;
        c10::cuda::CUDAGuard device_guard(input_hidden.device());
        c10::InferenceMode infer_guard;
        const ScopedNvtxRange nvtx_guard(kTeCppForwardNvtxMarker);

        cudaStream_t cuda_stream = c10::cuda::getCurrentCUDAStream(device_index_).stream();
        CUstream cu_stream = reinterpret_cast<CUstream>(cuda_stream);
        TVMFFIStreamGuard stream_guard(tvm_env_set_stream_, device_index_, static_cast<void*>(cuda_stream));

        const int64_t gemm_rows = gemm_m_bucket_ > 0 ? compute_bucket_m(seq_len, gemm_m_bucket_) : seq_len;
        ensure_workspaces(gemm_rows, input_hidden.options());
        if (cublaslt_enabled_ && cublaslt_handle_ != nullptr)
        {
            ensure_cublaslt_workspace(input_hidden.options());
        }
        if (gemm_rows > seq_len)
        {
            hidden_buf_.narrow(0, seq_len, gemm_rows - seq_len).zero_();
            attn_out_buf_.narrow(0, seq_len, gemm_rows - seq_len).zero_();
            swiglu_buf_.narrow(0, seq_len, gemm_rows - seq_len).zero_();
        }

        at::Tensor residual_view = residual_buf_.narrow(0, 0, seq_len);
        at::Tensor hidden_view = hidden_buf_.narrow(0, 0, seq_len);
        at::Tensor hidden_gemm_view = hidden_buf_.narrow(0, 0, gemm_rows);
        at::Tensor qkv_view = qkv_buf_.narrow(0, 0, seq_len);
        at::Tensor qkv_gemm_view = qkv_buf_.narrow(0, 0, gemm_rows);
        at::Tensor attn_out_view = attn_out_buf_.narrow(0, 0, seq_len);
        at::Tensor attn_out_2d_view = attn_out_view.view({seq_len, q_width_});
        at::Tensor attn_out_2d_gemm_view = attn_out_buf_.narrow(0, 0, gemm_rows).view({gemm_rows, q_width_});
        at::Tensor gate_up_view = gate_up_buf_.narrow(0, 0, seq_len);
        at::Tensor gate_up_gemm_view = gate_up_buf_.narrow(0, 0, gemm_rows);
        at::Tensor swiglu_view = swiglu_buf_.narrow(0, 0, seq_len);
        at::Tensor swiglu_gemm_view = swiglu_buf_.narrow(0, 0, gemm_rows);
        at::Tensor partial_fp32_view;
        at::Tensor partial_fp32_gemm_view;
        if (fp32_partials_)
        {
            partial_fp32_view = partial_fp32_buf_.narrow(0, 0, seq_len);
            partial_fp32_gemm_view = partial_fp32_buf_.narrow(0, 0, gemm_rows);
        }

        const int64_t qkv_base_offset = qkv_view.storage_offset();
        at::Tensor q_strided
            = qkv_view.as_strided({seq_len, num_heads_q_, head_dim_}, {qkv_width_, head_dim_, 1}, qkv_base_offset);
        at::Tensor k_strided = qkv_view.as_strided(
            {seq_len, num_heads_kv_, head_dim_}, {qkv_width_, head_dim_, 1}, qkv_base_offset + q_width_);
        at::Tensor v_strided = qkv_view.as_strided(
            {seq_len, num_heads_kv_, head_dim_}, {qkv_width_, head_dim_, 1}, qkv_base_offset + q_width_ + kv_width_);

        at::Tensor q_contig_view;
        at::Tensor k_contig_view;
        at::Tensor v_contig_view;
        if (!strided_qkv_)
        {
            q_contig_view = q_contig_buf_.narrow(0, 0, seq_len);
            k_contig_view = k_contig_buf_.narrow(0, 0, seq_len);
            v_contig_view = v_contig_buf_.narrow(0, 0, seq_len);
        }

        residual_view.copy_(input_hidden);

        std::vector<at::Tensor> allreduce_vec(1);
        int const qk_rope_grid_y = static_cast<int>((num_heads_q_ + num_heads_kv_ + 15) / 16);
        int const swiglu_grid_y = static_cast<int>((local_ffn_ + 1023) / 1024);
        int64_t call_allreduce_count = 0;

        for (size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx)
        {
            LayerWeights const& layer = layers_[layer_idx];

            if (layer_idx == 0)
            {
                call_rmsnorm(residual_view, layer.input_norm, hidden_view, seq_len, layer.eps, layer_idx);
            }
            else
            {
                call_fused_add_rmsnorm(hidden_view, residual_view, layer.input_norm, seq_len, layer.eps, layer_idx);
            }

            run_linear_bf16(hidden_gemm_view, layer.qkv_weight_t, layer.qkv_bias, qkv_gemm_view, cuda_stream);

            launch_qk_norm_rope(
                qkv_view, layer.q_norm, layer.k_norm, positions, static_cast<int>(seq_len), qk_rope_grid_y, cu_stream);

            at::Tensor q_attn_arg;
            at::Tensor const* k_attn_ptr = nullptr;
            at::Tensor const* v_attn_ptr = nullptr;
            if (strided_qkv_)
            {
                q_attn_arg = q_strided;
                k_attn_ptr = &k_strided;
                v_attn_ptr = &v_strided;
            }
            else
            {
                q_contig_view.copy_(q_strided);
                k_contig_view.copy_(k_strided);
                v_contig_view.copy_(v_strided);
                q_attn_arg = q_contig_view;
                k_attn_ptr = &k_contig_view;
                v_attn_ptr = &v_contig_view;
            }

            std::optional<at::Tensor> out_opt(attn_out_view);
            std::optional<at::Tensor> seqused_k_opt = std::nullopt;
            std::optional<const at::Tensor> leftpad_k_opt = std::nullopt;
            std::optional<at::Tensor> block_table_opt = std::nullopt;
            std::optional<at::Tensor> alibi_opt = std::nullopt;
            std::optional<at::Generator> gen_opt = std::nullopt;

            std::vector<at::Tensor> fa_outputs = flash_varlen_fwd_(q_attn_arg, *k_attn_ptr, *v_attn_ptr, out_opt,
                offsets, offsets, seqused_k_opt, leftpad_k_opt, block_table_opt, alibi_opt, static_cast<int>(seq_len),
                static_cast<int>(seq_len), 0.0f, softmax_scale_, false, true, -1, -1, 0.0f, false, gen_opt);

            TORCH_CHECK(!fa_outputs.empty(), "flash::mha_varlen_fwd returned empty output vector");
            at::Tensor const& fa_out = fa_outputs[0];
            at::Tensor attn_2d;
            bool attn_uses_gemm_buf = false;
            if (fa_out.data_ptr() == attn_out_view.data_ptr() && fa_out.is_contiguous())
            {
                attn_2d = gemm_rows > seq_len ? attn_out_2d_gemm_view : attn_out_2d_view;
                attn_uses_gemm_buf = gemm_rows > seq_len;
            }
            else
            {
                attn_2d = fa_out.contiguous().view({seq_len, q_width_});
            }

            if (attn_replicated_)
            {
                run_linear_bf16(attn_2d, layer.o_weight_t, layer.o_bias_bf16,
                    attn_uses_gemm_buf ? hidden_gemm_view : hidden_view, cuda_stream);
            }
            else
            {
                call_allreduce_count
                    += run_projection_reduce(attn_2d, layer.o_weight_t, layer.o_bias_bf16, layer.o_bias_fp32,
                        hidden_view, attn_uses_gemm_buf ? hidden_gemm_view : hidden_view, partial_fp32_view,
                        attn_uses_gemm_buf ? partial_fp32_gemm_view : partial_fp32_view, allreduce_vec, cuda_stream);
            }

            call_fused_add_rmsnorm(hidden_view, residual_view, layer.post_attn_norm, seq_len, layer.eps, layer_idx);

            run_linear_bf16(
                hidden_gemm_view, layer.gate_up_weight_t, layer.gate_up_bias, gate_up_gemm_view, cuda_stream);

            launch_swiglu(swiglu_view, gate_up_view, static_cast<int>(seq_len), swiglu_grid_y, cu_stream);

            call_allreduce_count += run_projection_reduce(swiglu_gemm_view, layer.down_weight_t, layer.down_bias_bf16,
                layer.down_bias_fp32, hidden_view, hidden_gemm_view, partial_fp32_view, partial_fp32_gemm_view,
                allreduce_vec, cuda_stream);
        }

        allreduce_vec[0].reset();
        last_call_allreduce_count_ = call_allreduce_count;
        ++calls_count_;
        return at::add(hidden_view, residual_view);
    }

private:
    void configure_cluster_attribute(TritonKernelSpec const& spec)
    {
        if (spec.num_ctas == 16 && cu_func_set_attribute_ != nullptr)
        {
            CUresult status = cu_func_set_attribute_(spec.func, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1);
            check_cu_result(status, "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED)");
        }
    }

    void check_cu_result(CUresult status, char const* context) const
    {
        if (status == CUDA_SUCCESS)
        {
            return;
        }
        char const* err_str = "unknown CUDA driver error";
        if (cu_get_error_string_ != nullptr)
        {
            cu_get_error_string_(status, &err_str);
        }
        throw std::runtime_error(std::string(context) + " failed (CUresult=" + std::to_string(static_cast<int>(status))
            + "): " + (err_str != nullptr ? err_str : "unknown"));
    }

    void ensure_workspaces(int64_t seq_len, at::TensorOptions const& bf16_opts)
    {
        bool const need_alloc = seq_len > workspace_capacity_;
        bool const need_contig_qkv = !strided_qkv_ && (!q_contig_buf_.defined() || need_alloc);
        if (!need_alloc && !need_contig_qkv)
        {
            return;
        }
        if (need_alloc)
        {
            const int64_t new_cap = std::max<int64_t>(seq_len, 256);
            residual_buf_ = at::empty({new_cap, hidden_size_}, bf16_opts);
            hidden_buf_ = at::empty({new_cap, hidden_size_}, bf16_opts);
            qkv_buf_ = at::empty({new_cap, qkv_width_}, bf16_opts);
            attn_out_buf_ = at::empty({new_cap, num_heads_q_, head_dim_}, bf16_opts);
            gate_up_buf_ = at::empty({new_cap, 2 * local_ffn_}, bf16_opts);
            swiglu_buf_ = at::empty({new_cap, local_ffn_}, bf16_opts);
            if (fp32_partials_)
            {
                partial_fp32_buf_ = at::empty({new_cap, hidden_size_}, bf16_opts.dtype(at::kFloat));
            }
            workspace_capacity_ = new_cap;
        }
        if (!strided_qkv_)
        {
            q_contig_buf_ = at::empty({workspace_capacity_, num_heads_q_, head_dim_}, bf16_opts);
            k_contig_buf_ = at::empty({workspace_capacity_, num_heads_kv_, head_dim_}, bf16_opts);
            v_contig_buf_ = at::empty({workspace_capacity_, num_heads_kv_, head_dim_}, bf16_opts);
        }
    }

    void call_tvm_checked(
        void* func_handle, H3TVMFFIAny* args, int32_t num_args, char const* op_name, size_t layer_idx) const
    {
        H3TVMFFIAny result{};
        result.type_index = kTvmFfiNone;
        int const rc = tvm_function_call_(func_handle, args, num_args, &result);
        if (result.type_index >= kTvmFfiStaticObjectBegin && result.v_ptr != nullptr && tvm_object_decref_ != nullptr)
        {
            tvm_object_decref_(result.v_ptr);
        }
        if (rc != 0)
        {
            if (tvm_error_move_ != nullptr)
            {
                void* err_obj = nullptr;
                tvm_error_move_(&err_obj);
                if (err_obj != nullptr && tvm_object_decref_ != nullptr)
                {
                    tvm_object_decref_(err_obj);
                }
            }
            throw std::runtime_error(std::string("TVMFFIFunctionCall failed for ") + op_name + " at layer "
                + std::to_string(layer_idx) + " (rc=" + std::to_string(rc) + ")");
        }
    }

    void call_rmsnorm(at::Tensor const& input_2d, at::Tensor const& weight_1d, at::Tensor const& output_2d,
        int64_t seq_len, double eps, size_t layer_idx) const
    {
        int64_t shape_2d[2] = {seq_len, hidden_size_};
        int64_t strides_2d[2] = {hidden_size_, 1};
        int64_t shape_1d[1] = {hidden_size_};
        int64_t strides_1d[1] = {1};

        H3DLTensor dl_input = make_bf16_dltensor(input_2d.data_ptr(), device_index_, 2, shape_2d, strides_2d);
        H3DLTensor dl_weight = make_bf16_dltensor(weight_1d.data_ptr(), device_index_, 1, shape_1d, strides_1d);
        H3DLTensor dl_output = make_bf16_dltensor(output_2d.data_ptr(), device_index_, 2, shape_2d, strides_2d);

        H3TVMFFIAny args[5] = {
            make_dltensor_any(&dl_input),
            make_dltensor_any(&dl_weight),
            make_dltensor_any(&dl_output),
            make_int64_any(seq_len),
            make_float64_any(eps),
        };
        call_tvm_checked(rmsnorm_handle_, args, 5, "flashinfer_rmsnorm", layer_idx);
    }

    void call_fused_add_rmsnorm(at::Tensor const& input_2d, at::Tensor const& residual_2d, at::Tensor const& weight_1d,
        int64_t seq_len, double eps, size_t layer_idx) const
    {
        int64_t shape_2d[2] = {seq_len, hidden_size_};
        int64_t strides_2d[2] = {hidden_size_, 1};
        int64_t shape_1d[1] = {hidden_size_};
        int64_t strides_1d[1] = {1};

        H3DLTensor dl_input = make_bf16_dltensor(input_2d.data_ptr(), device_index_, 2, shape_2d, strides_2d);
        H3DLTensor dl_residual = make_bf16_dltensor(residual_2d.data_ptr(), device_index_, 2, shape_2d, strides_2d);
        H3DLTensor dl_weight = make_bf16_dltensor(weight_1d.data_ptr(), device_index_, 1, shape_1d, strides_1d);

        H3TVMFFIAny args[5] = {
            make_dltensor_any(&dl_input),
            make_dltensor_any(&dl_residual),
            make_dltensor_any(&dl_weight),
            make_int64_any(seq_len),
            make_float64_any(eps),
        };
        call_tvm_checked(fused_add_rmsnorm_handle_, args, 5, "flashinfer_fused_add_rmsnorm", layer_idx);
    }

    void launch_triton_kernel(TritonKernelSpec const& spec, int grid_x, int grid_y, int grid_z, CUstream cu_stream,
        void** params, char const* kernel_label) const
    {
        if (grid_x <= 0 || grid_y <= 0 || grid_z <= 0)
        {
            return;
        }

        CUlaunchAttribute attrs[6]{};
        int num_attrs = 0;

#ifdef CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE
        if (spec.shared_memory > 228 * 1024)
        {
            CUlaunchAttribute smem_attr{};
            smem_attr.id = CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE;
            smem_attr.value.sharedMemMode = CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY;
            attrs[num_attrs++] = smem_attr;
        }
#endif

#ifdef CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        if (spec.launch_pdl != 0)
        {
            CUlaunchAttribute pdl_attr{};
            pdl_attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            pdl_attr.value.programmaticStreamSerializationAllowed = 1;
            attrs[num_attrs++] = pdl_attr;
        }
#endif

#ifdef CU_LAUNCH_ATTRIBUTE_COOPERATIVE
        if (spec.launch_cooperative_grid != 0)
        {
            CUlaunchAttribute coop_attr{};
            coop_attr.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
            coop_attr.value.cooperative = 1;
            attrs[num_attrs++] = coop_attr;
        }
#endif

#ifdef CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        if (spec.num_ctas != 1)
        {
            CUlaunchAttribute cluster_attr{};
            cluster_attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            cluster_attr.value.clusterDim.x = static_cast<unsigned int>(spec.num_ctas);
            cluster_attr.value.clusterDim.y = 1;
            cluster_attr.value.clusterDim.z = 1;
            attrs[num_attrs++] = cluster_attr;

#ifdef CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
            CUlaunchAttribute sched_attr{};
            sched_attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE;
            sched_attr.value.clusterSchedulingPolicyPreference = CU_CLUSTER_SCHEDULING_POLICY_SPREAD;
            attrs[num_attrs++] = sched_attr;
#endif
        }
#endif

        if (cu_launch_kernel_ex_ != nullptr)
        {
            CUlaunchConfig config{};
            config.gridDimX = static_cast<unsigned int>(grid_x * spec.num_ctas);
            config.gridDimY = static_cast<unsigned int>(grid_y);
            config.gridDimZ = static_cast<unsigned int>(grid_z);
            config.blockDimX = static_cast<unsigned int>(32 * spec.num_warps);
            config.blockDimY = 1;
            config.blockDimZ = 1;
            config.sharedMemBytes = static_cast<unsigned int>(spec.shared_memory);
            config.hStream = cu_stream;
            config.attrs = attrs;
            config.numAttrs = static_cast<unsigned int>(num_attrs);
            CUresult status = cu_launch_kernel_ex_(&config, spec.func, params, nullptr);
            check_cu_result(status, kernel_label);
            return;
        }

        TORCH_CHECK(num_attrs == 0 && cu_launch_kernel_ != nullptr, kernel_label,
            " requires cuLaunchKernelEx for launch attributes");
        CUresult status
            = cu_launch_kernel_(spec.func, static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y),
                static_cast<unsigned int>(grid_z), static_cast<unsigned int>(32 * spec.num_warps), 1, 1,
                static_cast<unsigned int>(spec.shared_memory), cu_stream, params, nullptr);
        check_cu_result(status, kernel_label);
    }

    void launch_qk_norm_rope(at::Tensor const& qkv_view, at::Tensor const& q_norm, at::Tensor const& k_norm,
        at::Tensor const& positions, int grid_x, int grid_y, CUstream cu_stream) const
    {
        CUdeviceptr ptr_qkv = reinterpret_cast<CUdeviceptr>(qkv_view.data_ptr());
        CUdeviceptr ptr_q_norm = reinterpret_cast<CUdeviceptr>(q_norm.data_ptr());
        CUdeviceptr ptr_k_norm = reinterpret_cast<CUdeviceptr>(k_norm.data_ptr());
        CUdeviceptr ptr_positions = reinterpret_cast<CUdeviceptr>(positions.data_ptr());
        CUdeviceptr ptr_global_scratch = qk_rope_spec_.global_scratch;
        CUdeviceptr ptr_profile_scratch = qk_rope_spec_.profile_scratch;
        void* params[6] = {
            &ptr_qkv,
            &ptr_q_norm,
            &ptr_k_norm,
            &ptr_positions,
            &ptr_global_scratch,
            &ptr_profile_scratch,
        };
        launch_triton_kernel(qk_rope_spec_, grid_x, grid_y, 1, cu_stream, params, "text_qk_norm_rope");
    }

    void launch_swiglu(
        at::Tensor const& swiglu_view, at::Tensor const& gate_up_view, int grid_x, int grid_y, CUstream cu_stream) const
    {
        CUdeviceptr ptr_out = reinterpret_cast<CUdeviceptr>(swiglu_view.data_ptr());
        CUdeviceptr ptr_in = reinterpret_cast<CUdeviceptr>(gate_up_view.data_ptr());
        CUdeviceptr ptr_scale = 0;
        int32_t stride_i32 = static_cast<int32_t>(2 * local_ffn_);
        int64_t stride_i64 = static_cast<int64_t>(2 * local_ffn_);
        int32_t width_i32 = static_cast<int32_t>(local_ffn_);
        int64_t width_i64 = static_cast<int64_t>(local_ffn_);
        CUdeviceptr ptr_global_scratch = swiglu_spec_.global_scratch;
        CUdeviceptr ptr_profile_scratch = swiglu_spec_.profile_scratch;

        void* params[7];
        int param_idx = 0;
        params[param_idx++] = &ptr_out;
        params[param_idx++] = &ptr_in;
        if (swiglu_spec_.has_scale_arg)
        {
            params[param_idx++] = &ptr_scale;
        }
        params[param_idx++]
            = swiglu_spec_.stride_is_i64 ? static_cast<void*>(&stride_i64) : static_cast<void*>(&stride_i32);
        params[param_idx++]
            = swiglu_spec_.width_is_i64 ? static_cast<void*>(&width_i64) : static_cast<void*>(&width_i32);
        params[param_idx++] = &ptr_global_scratch;
        params[param_idx++] = &ptr_profile_scratch;

        launch_triton_kernel(swiglu_spec_, grid_x, grid_y, 1, cu_stream, params, "swiglu");
    }

    void ensure_cublaslt_workspace(at::TensorOptions const& opts)
    {
        if (!cublaslt_workspace_.defined())
        {
            cublaslt_workspace_ = at::empty({static_cast<int64_t>(kCublasLtWorkspaceBytes)}, opts.dtype(at::kByte));
        }
    }

    bool populate_matmul_descs(CublasLtDescGuard& guard, int64_t rows_m, int64_t out_cols, int64_t in_cols,
        bool out_fp32, bool has_bias, bool trans_a, void const* bias_ptr) const
    {
        guard.api = &cublaslt_api_;
        if (cublaslt_api_.matmul_desc_create(&guard.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
        {
            return false;
        }
        cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_b = CUBLAS_OP_N;
        if (cublaslt_api_.matmul_desc_set_attr(guard.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a))
                != CUBLAS_STATUS_SUCCESS
            || cublaslt_api_.matmul_desc_set_attr(guard.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b))
                != CUBLAS_STATUS_SUCCESS)
        {
            return false;
        }
        if (has_bias)
        {
            cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
            cudaDataType_t bias_dtype = out_fp32 ? CUDA_R_32F : CUDA_R_16BF;
            void const* eff_bias
                = bias_ptr != nullptr ? bias_ptr : static_cast<void const*>(cublaslt_workspace_.data_ptr());
            if (eff_bias == nullptr)
            {
                return false;
            }
            if (cublaslt_api_.matmul_desc_set_attr(
                    guard.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue))
                    != CUBLAS_STATUS_SUCCESS
                || cublaslt_api_.matmul_desc_set_attr(
                       guard.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &eff_bias, sizeof(eff_bias))
                    != CUBLAS_STATUS_SUCCESS
                || cublaslt_api_.matmul_desc_set_attr(
                       guard.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dtype, sizeof(bias_dtype))
                    != CUBLAS_STATUS_SUCCESS)
            {
                return false;
            }
        }
        const uint64_t a_rows = static_cast<uint64_t>(trans_a ? in_cols : out_cols);
        const uint64_t a_cols = static_cast<uint64_t>(trans_a ? out_cols : in_cols);
        const int64_t a_ld = trans_a ? in_cols : out_cols;
        const cudaDataType_t out_dtype = out_fp32 ? CUDA_R_32F : CUDA_R_16BF;
        if (cublaslt_api_.matrix_layout_create(&guard.mat_a, CUDA_R_16BF, a_rows, a_cols, a_ld) != CUBLAS_STATUS_SUCCESS
            || cublaslt_api_.matrix_layout_create(
                   &guard.mat_b, CUDA_R_16BF, static_cast<uint64_t>(in_cols), static_cast<uint64_t>(rows_m), in_cols)
                != CUBLAS_STATUS_SUCCESS
            || cublaslt_api_.matrix_layout_create(
                   &guard.mat_c, out_dtype, static_cast<uint64_t>(out_cols), static_cast<uint64_t>(rows_m), out_cols)
                != CUBLAS_STATUS_SUCCESS
            || cublaslt_api_.matrix_layout_create(
                   &guard.mat_d, out_dtype, static_cast<uint64_t>(out_cols), static_cast<uint64_t>(rows_m), out_cols)
                != CUBLAS_STATUS_SUCCESS)
        {
            return false;
        }
        return true;
    }

    bool check_algo_for_exact_m(
        GemmAlgoKey const& bucket_key, CachedGemmAlgo const& cached, int64_t exact_m, void const* bias_ptr)
    {
        if (exact_m == bucket_key.m_bucket)
        {
            return true;
        }
        ExactMCheckKey check_key{exact_m, bucket_key};
        auto iter = verified_exact_m_.find(check_key);
        if (iter != verified_exact_m_.end())
        {
            return iter->second;
        }
        CublasLtDescGuard guard;
        bool compatible = false;
        if (populate_matmul_descs(guard, exact_m, bucket_key.out_cols, bucket_key.in_cols, bucket_key.out_fp32,
                bucket_key.has_bias, bucket_key.trans_a, bias_ptr))
        {
            cublasLtMatmulHeuristicResult_t check_result{};
            if (cublaslt_api_.algo_check(cublaslt_handle_, guard.desc, guard.mat_a, guard.mat_b, guard.mat_c,
                    guard.mat_d, &cached.algo, &check_result)
                    == CUBLAS_STATUS_SUCCESS
                && check_result.state == CUBLAS_STATUS_SUCCESS && check_result.workspaceSize <= kCublasLtWorkspaceBytes)
            {
                compatible = true;
            }
        }
        verified_exact_m_.emplace(check_key, compatible);
        return compatible;
    }

    CachedGemmAlgo const& find_or_query_bucket_algo(GemmAlgoKey const& key, void const* bias_ptr)
    {
        auto iter = algo_cache_.find(key);
        if (iter != algo_cache_.end())
        {
            return iter->second;
        }
        CachedGemmAlgo entry{};
        CublasLtDescGuard guard;
        if (populate_matmul_descs(
                guard, key.m_bucket, key.out_cols, key.in_cols, key.out_fp32, key.has_bias, key.trans_a, bias_ptr)
            && cublaslt_api_.matmul_pref_create(&guard.pref) == CUBLAS_STATUS_SUCCESS)
        {
            size_t max_ws = kCublasLtWorkspaceBytes;
            if (cublaslt_api_.matmul_pref_set_attr(
                    guard.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws))
                == CUBLAS_STATUS_SUCCESS)
            {
                constexpr int kMaxHeuristicResults = 16;
                cublasLtMatmulHeuristicResult_t results[kMaxHeuristicResults]{};
                int returned_count = 0;
                if (cublaslt_api_.algo_get_heuristic(cublaslt_handle_, guard.desc, guard.mat_a, guard.mat_b,
                        guard.mat_c, guard.mat_d, guard.pref, kMaxHeuristicResults, results, &returned_count)
                        == CUBLAS_STATUS_SUCCESS
                    && returned_count > 0)
                {
                    const int64_t probe_m = std::max<int64_t>(1, key.m_bucket - 13);
                    CublasLtDescGuard probe_guard;
                    bool const probe_ready = populate_matmul_descs(probe_guard, probe_m, key.out_cols, key.in_cols,
                        key.out_fp32, key.has_bias, key.trans_a, bias_ptr);
                    int fallback_idx = -1;
                    int preferred_idx = -1;
                    for (int cand_idx = 0; cand_idx < returned_count; ++cand_idx)
                    {
                        if (results[cand_idx].state != CUBLAS_STATUS_SUCCESS
                            || results[cand_idx].workspaceSize > kCublasLtWorkspaceBytes)
                        {
                            continue;
                        }
                        if (fallback_idx < 0)
                        {
                            fallback_idx = cand_idx;
                        }
                        if (probe_ready)
                        {
                            cublasLtMatmulHeuristicResult_t probe_res{};
                            if (cublaslt_api_.algo_check(cublaslt_handle_, probe_guard.desc, probe_guard.mat_a,
                                    probe_guard.mat_b, probe_guard.mat_c, probe_guard.mat_d, &results[cand_idx].algo,
                                    &probe_res)
                                    == CUBLAS_STATUS_SUCCESS
                                && probe_res.state == CUBLAS_STATUS_SUCCESS
                                && probe_res.workspaceSize <= kCublasLtWorkspaceBytes)
                            {
                                preferred_idx = cand_idx;
                                break;
                            }
                        }
                        else
                        {
                            preferred_idx = cand_idx;
                            break;
                        }
                    }
                    int const chosen_idx = preferred_idx >= 0 ? preferred_idx : fallback_idx;
                    if (chosen_idx >= 0)
                    {
                        entry.algo = results[chosen_idx].algo;
                        entry.workspace_size = results[chosen_idx].workspaceSize;
                        entry.valid = true;
                    }
                }
            }
        }
        auto inserted = algo_cache_.emplace(key, entry);
        return inserted.first->second;
    }

    bool execute_cublaslt_with_algo(at::Tensor const& input_2d, at::Tensor const& weight_t, void const* bias_ptr,
        at::Tensor& out_2d, GemmAlgoKey const& key, CachedGemmAlgo const& cached, cudaStream_t cuda_stream) const
    {
        const int64_t rows_m = input_2d.size(0);
        CublasLtDescGuard guard;
        if (!populate_matmul_descs(
                guard, rows_m, key.out_cols, key.in_cols, key.out_fp32, key.has_bias, key.trans_a, bias_ptr))
        {
            return false;
        }
        float const alpha_val = 1.0f;
        float const beta_val = 0.0f;
        void* ws_ptr = cublaslt_workspace_.defined() ? cublaslt_workspace_.data_ptr() : nullptr;
        const size_t ws_bytes = ws_ptr != nullptr ? kCublasLtWorkspaceBytes : 0;
        const cublasStatus_t status = cublaslt_api_.matmul(cublaslt_handle_, guard.desc, &alpha_val,
            weight_t.data_ptr(), guard.mat_a, input_2d.data_ptr(), guard.mat_b, &beta_val, out_2d.data_ptr(),
            guard.mat_c, out_2d.data_ptr(), guard.mat_d, &cached.algo, ws_ptr, ws_bytes, cuda_stream);
        return status == CUBLAS_STATUS_SUCCESS;
    }

    bool try_run_cublaslt_gemm(at::Tensor const& input_2d, at::Tensor const& weight_t,
        std::optional<at::Tensor> const& bias_opt, at::Tensor& out_2d, bool out_fp32, cudaStream_t cuda_stream)
    {
        if (!cublaslt_enabled_ || cublaslt_handle_ == nullptr || !input_2d.is_contiguous() || !out_2d.is_contiguous())
        {
            return false;
        }
        const int64_t rows_m = input_2d.size(0);
        const int64_t in_cols = input_2d.size(1);
        const int64_t out_cols = out_2d.size(1);
        bool trans_a = false;
        if (!detect_weight_t_trans_a(weight_t, in_cols, out_cols, trans_a))
        {
            return false;
        }
        bool const has_bias = bias_opt.has_value() && bias_opt->defined();
        void const* bias_ptr = has_bias ? bias_opt->data_ptr() : nullptr;
        const int64_t bucket_step = gemm_m_bucket_ > 0 ? gemm_m_bucket_ : kDefaultHeuristicBucketStep;
        const int64_t m_bucket = compute_bucket_m(rows_m, bucket_step);

        GemmAlgoKey key{m_bucket, out_cols, in_cols, out_fp32, has_bias, trans_a};
        CachedGemmAlgo const& cached = find_or_query_bucket_algo(key, bias_ptr);
        if (cached.valid && check_algo_for_exact_m(key, cached, rows_m, bias_ptr))
        {
            if (execute_cublaslt_with_algo(input_2d, weight_t, bias_ptr, out_2d, key, cached, cuda_stream))
            {
                ++cublaslt_hits_;
                return true;
            }
        }
        if (has_bias && out_fp32)
        {
            GemmAlgoKey no_bias_key{m_bucket, out_cols, in_cols, out_fp32, false, trans_a};
            CachedGemmAlgo const& fallback_cached = find_or_query_bucket_algo(no_bias_key, nullptr);
            if (fallback_cached.valid && check_algo_for_exact_m(no_bias_key, fallback_cached, rows_m, nullptr))
            {
                if (execute_cublaslt_with_algo(
                        input_2d, weight_t, nullptr, out_2d, no_bias_key, fallback_cached, cuda_stream))
                {
                    out_2d.add_(*bias_opt);
                    ++cublaslt_hits_;
                    return true;
                }
            }
        }
        return false;
    }

    void run_linear_bf16(at::Tensor const& input_2d, at::Tensor const& weight_t,
        std::optional<at::Tensor> const& bias_opt, at::Tensor& out_2d, cudaStream_t cuda_stream)
    {
        if (try_run_cublaslt_gemm(input_2d, weight_t, bias_opt, out_2d, false, cuda_stream))
        {
            return;
        }
        if (cublaslt_enabled_)
        {
            ++cublaslt_fallbacks_;
        }
        if (bias_opt.has_value() && bias_opt->defined())
        {
            at::addmm_out(out_2d, *bias_opt, input_2d, weight_t);
        }
        else
        {
            at::mm_out(out_2d, input_2d, weight_t);
        }
    }

    int64_t run_projection_reduce(at::Tensor const& input_2d, at::Tensor const& weight_t,
        std::optional<at::Tensor> const& bias_bf16, std::optional<at::Tensor> const& bias_fp32,
        at::Tensor& out_bf16_exact, at::Tensor& out_bf16_gemm, at::Tensor& partial_fp32_exact,
        at::Tensor& partial_fp32_gemm, std::vector<at::Tensor>& allreduce_vec, cudaStream_t cuda_stream)
    {
        if (fp32_partials_)
        {
            if (!try_run_cublaslt_gemm(input_2d, weight_t, bias_fp32, partial_fp32_gemm, true, cuda_stream))
            {
                if (cublaslt_enabled_)
                {
                    ++cublaslt_fallbacks_;
                }
                at::mm_out(partial_fp32_gemm, input_2d, weight_t, at::kFloat);
                if (bias_fp32.has_value() && bias_fp32->defined())
                {
                    partial_fp32_exact.add_(*bias_fp32);
                }
            }
            allreduce_vec[0] = partial_fp32_exact;
            c10::intrusive_ptr<c10d::Work> work = pg_->allreduce(allreduce_vec, ar_opts_);
            if (work != nullptr)
            {
                work->wait();
            }
            out_bf16_exact.copy_(partial_fp32_exact);
            return 1;
        }

        run_linear_bf16(input_2d, weight_t, bias_bf16, out_bf16_gemm, cuda_stream);
        if (pg_ != nullptr)
        {
            allreduce_vec[0] = out_bf16_exact;
            c10::intrusive_ptr<c10d::Work> work = pg_->allreduce(allreduce_vec, ar_opts_);
            if (work != nullptr)
            {
                work->wait();
            }
            return 1;
        }
        return 0;
    }

    int64_t hidden_size_;
    int64_t num_heads_q_;
    int64_t num_heads_kv_;
    int64_t head_dim_;
    int64_t q_width_;
    int64_t kv_width_;
    int64_t qkv_width_;
    int64_t local_ffn_;
    float softmax_scale_;
    bool fp32_partials_;
    bool strided_qkv_;
    bool attn_replicated_;
    int32_t device_index_;
    std::string pg_name_;

    void* rmsnorm_handle_ = nullptr;
    void* fused_add_rmsnorm_handle_ = nullptr;
    TritonKernelSpec qk_rope_spec_;
    TritonKernelSpec swiglu_spec_;

    CuLaunchKernelExFn cu_launch_kernel_ex_ = nullptr;
    CuLaunchKernelFn cu_launch_kernel_ = nullptr;
    CuFuncSetAttributeFn cu_func_set_attribute_ = nullptr;
    CuGetErrorStringFn cu_get_error_string_ = nullptr;

    TvmFunctionCallFn tvm_function_call_ = nullptr;
    TvmEnvSetStreamFn tvm_env_set_stream_ = nullptr;
    TvmErrorMoveFn tvm_error_move_ = nullptr;
    TvmObjectDecRefFn tvm_object_decref_ = nullptr;

    FlashVarlenFwdFn flash_varlen_fwd_ = nullptr;

    c10::intrusive_ptr<c10d::ProcessGroup> pg_;
    c10d::AllreduceOptions ar_opts_;

    std::vector<LayerWeights> layers_;

    int64_t workspace_capacity_ = 0;
    int64_t calls_count_ = 0;
    int64_t last_call_allreduce_count_ = 0;
    at::Tensor residual_buf_;
    at::Tensor hidden_buf_;
    at::Tensor qkv_buf_;
    at::Tensor attn_out_buf_;
    at::Tensor gate_up_buf_;
    at::Tensor swiglu_buf_;
    at::Tensor partial_fp32_buf_;
    at::Tensor q_contig_buf_;
    at::Tensor k_contig_buf_;
    at::Tensor v_contig_buf_;

    bool cublaslt_enabled_ = false;
    int64_t gemm_m_bucket_ = 0;
    int64_t cublaslt_hits_ = 0;
    int64_t cublaslt_fallbacks_ = 0;
    CublasLtApi cublaslt_api_{};
    cublasLtHandle_t cublaslt_handle_ = nullptr;
    at::Tensor cublaslt_workspace_;
    std::unordered_map<GemmAlgoKey, CachedGemmAlgo, GemmAlgoKeyHash> algo_cache_;
    std::unordered_map<ExactMCheckKey, bool, ExactMCheckKeyHash> verified_exact_m_;
};

} // namespace h3_te_cpp

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    py::class_<h3_te_cpp::TextEncoderRunner>(module, "TextEncoderRunner")
        .def(py::init<int64_t, int64_t, int64_t, int64_t, int64_t, float, bool, bool, int32_t, std::string const&,
                 std::string const&, std::string const&, uint64_t, uint64_t, uint64_t, int, int, int, int, int,
                 uint64_t, uint64_t, uint64_t, int, int, int, int, int, uint64_t, uint64_t, bool, bool, bool, bool>(),
            py::arg("hidden_size"), py::arg("num_heads_q"), py::arg("num_heads_kv"), py::arg("head_dim"),
            py::arg("local_ffn"), py::arg("softmax_scale"), py::arg("fp32_partials"), py::arg("strided_qkv"),
            py::arg("device_index"), py::arg("pg_name"), py::arg("tvm_ffi_so_path"), py::arg("flash_attn_so_path"),
            py::arg("rmsnorm_handle"), py::arg("fused_add_rmsnorm_handle"), py::arg("qk_rope_func"),
            py::arg("qk_rope_num_warps"), py::arg("qk_rope_num_ctas"), py::arg("qk_rope_shared_mem"),
            py::arg("qk_rope_coop"), py::arg("qk_rope_pdl"), py::arg("qk_rope_global_scratch"),
            py::arg("qk_rope_profile_scratch"), py::arg("swiglu_func"), py::arg("swiglu_num_warps"),
            py::arg("swiglu_num_ctas"), py::arg("swiglu_shared_mem"), py::arg("swiglu_coop"), py::arg("swiglu_pdl"),
            py::arg("swiglu_global_scratch"), py::arg("swiglu_profile_scratch"), py::arg("swiglu_has_scale_arg"),
            py::arg("swiglu_stride_is_i64"), py::arg("swiglu_width_is_i64"), py::arg("attn_replicated") = false)
        .def("add_layer", &h3_te_cpp::TextEncoderRunner::add_layer, py::arg("qkv_weight_t"), py::arg("qkv_bias"),
            py::arg("o_weight_t"), py::arg("o_bias_bf16"), py::arg("o_bias_fp32"), py::arg("gate_up_weight_t"),
            py::arg("gate_up_bias"), py::arg("down_weight_t"), py::arg("down_bias_bf16"), py::arg("down_bias_fp32"),
            py::arg("input_norm"), py::arg("q_norm"), py::arg("k_norm"), py::arg("post_attn_norm"), py::arg("eps"))
        .def("forward", &h3_te_cpp::TextEncoderRunner::forward, py::arg("input_hidden"), py::arg("positions"),
            py::arg("offsets"))
        .def("set_strided_qkv", &h3_te_cpp::TextEncoderRunner::set_strided_qkv, py::arg("enabled"))
        .def_property_readonly("strided_qkv", &h3_te_cpp::TextEncoderRunner::strided_qkv)
        .def_property_readonly("attn_replicated", &h3_te_cpp::TextEncoderRunner::attn_replicated)
        .def_property_readonly("last_call_allreduce_count", &h3_te_cpp::TextEncoderRunner::last_call_allreduce_count)
        .def_property_readonly("num_layers", &h3_te_cpp::TextEncoderRunner::num_layers)
        .def_property_readonly("workspace_capacity", &h3_te_cpp::TextEncoderRunner::workspace_capacity)
        .def_property_readonly("calls_count", &h3_te_cpp::TextEncoderRunner::calls_count)
        .def_property_readonly("dispatch_marker", &h3_te_cpp::TextEncoderRunner::dispatch_marker)
        .def_property_readonly("cublaslt_enabled", &h3_te_cpp::TextEncoderRunner::cublaslt_enabled)
        .def_property_readonly("gemm_m_bucket", &h3_te_cpp::TextEncoderRunner::gemm_m_bucket)
        .def_property_readonly("cublaslt_hits", &h3_te_cpp::TextEncoderRunner::cublaslt_hits)
        .def_property_readonly("cublaslt_fallbacks", &h3_te_cpp::TextEncoderRunner::cublaslt_fallbacks)
        .def_property_readonly("cublaslt_cached_algos", &h3_te_cpp::TextEncoderRunner::cublaslt_cached_algos)
        .def("warmup_gemm_buckets", &h3_te_cpp::TextEncoderRunner::warmup_gemm_buckets, py::arg("buckets"))
        .def("reset_workspaces", &h3_te_cpp::TextEncoderRunner::reset_workspaces);
}
