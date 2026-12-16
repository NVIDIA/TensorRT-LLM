/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * CBTS LD_PRELOAD CUDA kernel & CUDA Graph replay attribution probe.
 *
 * Intercepts CUDA Runtime (`cudaLaunchKernel`, `cudaLaunchKernelExC`) and Driver
 * (`cuLaunchKernel`, `cuLaunchKernelEx`) launches plus CUDA stream capture and
 * graph replay (`cudaStreamBeginCapture`, `cudaStreamEndCapture`,
 * `cudaGraphInstantiate*`, `cudaGraphLaunch`, `cuGraphInstantiate*`, `cuGraphLaunch`)
 * via `dlsym(RTLD_NEXT, ...)`.
 *
 * Zero CUDA toolkit header build dependency: uses ABI-compatible opaque handle
 * typedefs so the shared library builds with any POSIX C11 compiler (`cc`/`gcc`).
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int cudaError_t;
typedef int CUresult;
typedef void* cudaStream_t;
typedef void* cudaGraph_t;
typedef void* cudaGraphExec_t;
typedef void* CUfunction;
typedef void* CUstream;
typedef void* CUgraph;
typedef void* CUgraphExec;

typedef struct
{
    unsigned int x, y, z;
} cbts_dim3_t;

typedef struct
{
    cbts_dim3_t gridDim;
    cbts_dim3_t blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    void* attrs;
    unsigned int numAttrs;
} cbts_cudaLaunchConfig_t;

typedef struct
{
    unsigned int gridDimX, gridDimY, gridDimZ;
    unsigned int blockDimX, blockDimY, blockDimZ;
    unsigned int sharedMemBytes;
    CUstream hStream;
    void* attrs;
    unsigned int numAttrs;
} cbts_CUlaunchConfig_t;

#define CBTS_MAX_PENDING 32768
#define CBTS_MAX_SYM_LEN 1024
#define CBTS_MAX_STREAMS 256
#define CBTS_MAX_GRAPHS 512
#define CBTS_MAX_GRAPH_KERNELS 1024

typedef struct
{
    void* func;
    cbts_dim3_t gridDim;
    cbts_dim3_t blockDim;
    unsigned int sharedMemBytes;
    void** kernelParams;
    void** extra;
} cbts_cudaKernelNodeParams_t;

typedef struct
{
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ;
    unsigned int blockDimX, blockDimY, blockDimZ;
    unsigned int sharedMemBytes;
    void** kernelParams;
    void** extra;
    void* kern;
    void* ctx;
} cbts_CUkernelNodeParamsV2_t;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pid_t g_owner_pid = 0;
static int g_overflow_taint = 0;

/* Open-addressed hash table for distinct kernel portal strings in current test context. */
static char g_pending[CBTS_MAX_PENDING][CBTS_MAX_SYM_LEN];
static uint8_t g_pending_used[CBTS_MAX_PENDING];
static size_t g_pending_count = 0;

typedef struct
{
    void* handle;
    size_t count;
    char kernels[CBTS_MAX_GRAPH_KERNELS][CBTS_MAX_SYM_LEN];
} cbts_kernel_bag_t;

static cbts_kernel_bag_t g_capturing_streams[CBTS_MAX_STREAMS];
static cbts_kernel_bag_t g_graphs[CBTS_MAX_GRAPHS];
static cbts_kernel_bag_t g_graph_execs[CBTS_MAX_GRAPHS];

static void cbts_check_fork_locked(void)
{
    pid_t cur = getpid();
    if (g_owner_pid == 0)
    {
        g_owner_pid = cur;
    }
    else if (g_owner_pid != cur)
    {
        /* Forked child starts with a clean pending set so parent kernels are not re-spooled. */
        memset(g_pending_used, 0, sizeof(g_pending_used));
        g_pending_count = 0;
        g_overflow_taint = 0;
        g_owner_pid = cur;
    }
}

static uint64_t cbts_hash_str(char const* s)
{
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char const* p = (unsigned char const*) s; *p; ++p)
    {
        h ^= (uint64_t) (*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static void cbts_insert_pending_locked(char const* sym)
{
    cbts_check_fork_locked();
    if (!sym || !sym[0])
    {
        return;
    }
    if (strlen(sym) >= CBTS_MAX_SYM_LEN - 1)
    {
        g_overflow_taint = 1;
    }
    if (g_pending_count >= (CBTS_MAX_PENDING * 3) / 4)
    {
        g_overflow_taint = 1;
        return;
    }
    uint64_t mask = CBTS_MAX_PENDING - 1;
    uint64_t idx = cbts_hash_str(sym) & mask;
    for (size_t step = 0; step < CBTS_MAX_PENDING; ++step)
    {
        if (!g_pending_used[idx])
        {
            strncpy(g_pending[idx], sym, CBTS_MAX_SYM_LEN - 1);
            g_pending[idx][CBTS_MAX_SYM_LEN - 1] = '\0';
            g_pending_used[idx] = 1;
            g_pending_count++;
            return;
        }
        if (strncmp(g_pending[idx], sym, CBTS_MAX_SYM_LEN) == 0)
        {
            return;
        }
        idx = (idx + 1) & mask;
    }
    g_overflow_taint = 1;
}

static void cbts_bag_append(cbts_kernel_bag_t* bag, char const* sym)
{
    if (!bag || !sym || !sym[0])
    {
        return;
    }
    for (size_t i = 0; i < bag->count; ++i)
    {
        if (strncmp(bag->kernels[i], sym, CBTS_MAX_SYM_LEN) == 0)
        {
            return;
        }
    }
    if (bag->count >= CBTS_MAX_GRAPH_KERNELS)
    {
        g_overflow_taint = 1;
        return;
    }
    if (strlen(sym) >= CBTS_MAX_SYM_LEN - 1)
    {
        g_overflow_taint = 1;
    }
    strncpy(bag->kernels[bag->count], sym, CBTS_MAX_SYM_LEN - 1);
    bag->kernels[bag->count][CBTS_MAX_SYM_LEN - 1] = '\0';
    bag->count++;
}

static cbts_kernel_bag_t* cbts_find_or_alloc_bag(cbts_kernel_bag_t* arr, size_t cap, void* handle, int alloc_if_missing)
{
    if (!handle)
    {
        /* Stream 0 (legacy default stream) uses sentinel `(void*)1`. */
        handle = (void*) 1;
    }
    cbts_kernel_bag_t* free_slot = NULL;
    for (size_t i = 0; i < cap; ++i)
    {
        if (arr[i].handle == handle)
        {
            return &arr[i];
        }
        if (!free_slot && arr[i].handle == NULL)
        {
            free_slot = &arr[i];
        }
    }
    if (alloc_if_missing)
    {
        if (!free_slot)
        {
            /* Never overwrite an active slot; mark overflow taint so the test cannot be skipped. */
            g_overflow_taint = 1;
            return NULL;
        }
        free_slot->handle = handle;
        free_slot->count = 0;
        return free_slot;
    }
    return NULL;
}

static void cbts_note_launch(char const* sym, void* stream)
{
    if (!sym || !sym[0])
    {
        return;
    }
    pthread_mutex_lock(&g_mu);
    cbts_insert_pending_locked(sym);
    void* key = stream ? stream : (void*) 1;
    for (size_t i = 0; i < CBTS_MAX_STREAMS; ++i)
    {
        if (g_capturing_streams[i].handle == key)
        {
            cbts_bag_append(&g_capturing_streams[i], sym);
            break;
        }
    }
    pthread_mutex_unlock(&g_mu);
}

typedef CUresult (*cbts_cuFuncGetName_fn)(char const**, void*);
typedef cudaError_t (*cbts_cudaGetKernel_fn)(void**, void const*);
typedef CUresult (*cbts_cuLaunchKernel_fn)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int, CUstream, void**, void**);
typedef CUresult (*cbts_cuLaunchKernelEx_fn)(cbts_CUlaunchConfig_t const*, CUfunction, void**, void**);
typedef CUresult (*cbts_cuStreamBeginCapture_fn)(CUstream, int);
typedef CUresult (*cbts_cuStreamEndCapture_fn)(CUstream, CUgraph*);
typedef CUresult (*cbts_cuGraphInstantiate_fn)(CUgraphExec*, CUgraph, unsigned long long);
typedef CUresult (*cbts_cuGraphInstantiateLegacy_fn)(CUgraphExec*, CUgraph, void*, char*, size_t);
typedef CUresult (*cbts_cuGraphLaunch_fn)(CUgraphExec, CUstream);
typedef CUresult (*cbts_cuGraphAddKernelNode_fn)(void**, CUgraph, void const*, size_t, void const*);

static cbts_cuFuncGetName_fn g_real_cuFuncGetName = NULL;
static cbts_cuFuncGetName_fn g_real_cuKernelGetName = NULL;
static cbts_cudaGetKernel_fn g_real_cudaGetKernel = NULL;
static cbts_cuLaunchKernel_fn g_real_cuLaunchKernel = NULL;
static cbts_cuLaunchKernelEx_fn g_real_cuLaunchKernelEx = NULL;
static cbts_cuStreamBeginCapture_fn g_real_cuStreamBeginCapture = NULL;
static cbts_cuStreamEndCapture_fn g_real_cuStreamEndCapture = NULL;
static cbts_cuGraphInstantiate_fn g_real_cuGraphInstantiateWithFlags = NULL;
static cbts_cuGraphInstantiateLegacy_fn g_real_cuGraphInstantiateLegacy = NULL;
static cbts_cuGraphLaunch_fn g_real_cuGraphLaunch = NULL;
static cbts_cuGraphAddKernelNode_fn g_real_cuGraphAddKernelNode = NULL;
static cbts_cuGraphAddKernelNode_fn g_real_cuGraphAddKernelNodeV2 = NULL;

static void cbts_ensure_driver_name_resolvers(void)
{
    if (g_real_cuFuncGetName && g_real_cuKernelGetName)
    {
        return;
    }
    if (!g_real_cuFuncGetName)
    {
        g_real_cuFuncGetName = (cbts_cuFuncGetName_fn) dlsym(RTLD_NEXT, "cuFuncGetName");
        if (!g_real_cuFuncGetName)
        {
            g_real_cuFuncGetName = (cbts_cuFuncGetName_fn) dlsym(RTLD_DEFAULT, "cuFuncGetName");
        }
    }
    if (!g_real_cuKernelGetName)
    {
        g_real_cuKernelGetName = (cbts_cuFuncGetName_fn) dlsym(RTLD_NEXT, "cuKernelGetName");
        if (!g_real_cuKernelGetName)
        {
            g_real_cuKernelGetName = (cbts_cuFuncGetName_fn) dlsym(RTLD_DEFAULT, "cuKernelGetName");
        }
    }
#ifdef RTLD_NOLOAD
    if (!g_real_cuFuncGetName || !g_real_cuKernelGetName)
    {
        /* `libcudart` opens `libcuda.so.1` with `RTLD_LOCAL`, hiding it from `RTLD_DEFAULT`/`RTLD_NEXT`. */
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (h)
        {
            typedef CUresult (*gpa2_fn)(char const*, void**, int, uint64_t, void*);
            gpa2_fn gpa2 = (gpa2_fn) dlsym(h, "cuGetProcAddress_v2");
            if (!g_real_cuFuncGetName)
            {
                g_real_cuFuncGetName = (cbts_cuFuncGetName_fn) dlsym(h, "cuFuncGetName");
                if (!g_real_cuFuncGetName && gpa2)
                {
                    void* tmp = NULL;
                    if (gpa2("cuFuncGetName", &tmp, 11030, 0, NULL) == 0 && tmp)
                    {
                        g_real_cuFuncGetName = (cbts_cuFuncGetName_fn) tmp;
                    }
                }
            }
            if (!g_real_cuKernelGetName)
            {
                g_real_cuKernelGetName = (cbts_cuFuncGetName_fn) dlsym(h, "cuKernelGetName");
                if (!g_real_cuKernelGetName && gpa2)
                {
                    void* tmp = NULL;
                    if (gpa2("cuKernelGetName", &tmp, 12000, 0, NULL) == 0 && tmp)
                    {
                        g_real_cuKernelGetName = (cbts_cuFuncGetName_fn) tmp;
                    }
                }
            }
            dlclose(h);
        }
    }
#endif
}

static void cbts_format_kernel_sym(char const* name, char* out, size_t cap)
{
    if (!name || !name[0])
    {
        return;
    }
    int n = snprintf(out, cap, "cuda_kernel:%s", name);
    if (n < 0 || (size_t) n >= cap)
    {
        g_overflow_taint = 1;
    }
}

static void cbts_resolve_cuda_kernel_obj(void* kernel, char* out, size_t cap)
{
    out[0] = '\0';
    if (!kernel)
    {
        return;
    }
    cbts_ensure_driver_name_resolvers();
    char const* name = NULL;
    if (g_real_cuKernelGetName && g_real_cuKernelGetName(&name, kernel) == 0 && name && name[0])
    {
        cbts_format_kernel_sym(name, out, cap);
        return;
    }
    if (g_real_cuFuncGetName && g_real_cuFuncGetName(&name, kernel) == 0 && name && name[0])
    {
        cbts_format_kernel_sym(name, out, cap);
    }
}

static void cbts_resolve_driver_func(CUfunction f, char* out, size_t cap)
{
    out[0] = '\0';
    if (!f)
    {
        return;
    }
    cbts_ensure_driver_name_resolvers();
    char const* name = NULL;
    if (g_real_cuFuncGetName && g_real_cuFuncGetName(&name, f) == 0 && name && name[0])
    {
        cbts_format_kernel_sym(name, out, cap);
        return;
    }
    if (g_real_cuKernelGetName && g_real_cuKernelGetName(&name, f) == 0 && name && name[0])
    {
        cbts_format_kernel_sym(name, out, cap);
    }
}

static void cbts_resolve_host_func(void const* func, char* out, size_t cap)
{
    out[0] = '\0';
    if (!func)
    {
        return;
    }
    Dl_info info;
    if (dladdr(func, &info) && info.dli_sname && info.dli_sname[0])
    {
        cbts_format_kernel_sym(info.dli_sname, out, cap);
        return;
    }
    /* Non-`-rdynamic` executables or `-fvisibility=hidden` host stubs: query cudart's fatbin table. */
    if (!g_real_cudaGetKernel)
    {
        g_real_cudaGetKernel = (cbts_cudaGetKernel_fn) dlsym(RTLD_NEXT, "__cudaGetKernel");
        if (!g_real_cudaGetKernel)
        {
            g_real_cudaGetKernel = (cbts_cudaGetKernel_fn) dlsym(RTLD_NEXT, "cudaGetKernel");
        }
    }
    if (g_real_cudaGetKernel)
    {
        void* kern = NULL;
        if (g_real_cudaGetKernel(&kern, func) == 0 && kern)
        {
            cbts_resolve_cuda_kernel_obj(kern, out, cap);
        }
    }
}

/* --- Exported control / drain API consumed by Python `NativePortalTracker` --- */

__attribute__((visibility("default"))) size_t cbts_cuda_drain_kernels(char* out_buf, size_t buf_cap)
{
    size_t written = 0;
    pthread_mutex_lock(&g_mu);
    cbts_check_fork_locked();
    if (!out_buf || buf_cap < 2)
    {
        pthread_mutex_unlock(&g_mu);
        return 0;
    }
    for (size_t i = 0; i < CBTS_MAX_PENDING; ++i)
    {
        if (!g_pending_used[i])
        {
            continue;
        }
        size_t len = strlen(g_pending[i]);
        if (written + len + 1 >= buf_cap)
        {
            /* Stop here and keep remaining entries in `g_pending` for the caller's next chunk! */
            if (written == 0)
            {
                /* Single entry exceeds `buf_cap`: flag overflow taint and drop so caller never loops infinitely. */
                g_overflow_taint = 1;
                g_pending_used[i] = 0;
                if (g_pending_count > 0)
                {
                    g_pending_count--;
                }
            }
            break;
        }
        memcpy(out_buf + written, g_pending[i], len);
        out_buf[written + len] = '\n';
        written += len + 1;
        g_pending_used[i] = 0;
        if (g_pending_count > 0)
        {
            g_pending_count--;
        }
    }
    out_buf[written] = '\0';
    pthread_mutex_unlock(&g_mu);
    return written;
}

__attribute__((visibility("default"))) int cbts_cuda_consume_overflow(void)
{
    pthread_mutex_lock(&g_mu);
    cbts_check_fork_locked();
    int had = g_overflow_taint;
    g_overflow_taint = 0;
    pthread_mutex_unlock(&g_mu);
    return had;
}

__attribute__((visibility("default"))) void cbts_cuda_simulate_graph_add_kernel_node(
    void* graph, char const* kernel_name)
{
    if (!graph || !kernel_name || !kernel_name[0])
    {
        return;
    }
    char buf[CBTS_MAX_SYM_LEN];
    snprintf(buf, sizeof(buf), "cuda_kernel:%s", kernel_name);
    pthread_mutex_lock(&g_mu);
    cbts_check_fork_locked();
    cbts_kernel_bag_t* g_bag = cbts_find_or_alloc_bag(g_graphs, CBTS_MAX_GRAPHS, graph, 1);
    if (g_bag)
    {
        cbts_bag_append(g_bag, buf);
    }
    pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) void cbts_cuda_simulate_stream_begin_capture(void* stream)
{
    pthread_mutex_lock(&g_mu);
    cbts_kernel_bag_t* bag = cbts_find_or_alloc_bag(g_capturing_streams, CBTS_MAX_STREAMS, stream, 1);
    if (bag)
    {
        bag->count = 0;
    }
    pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) void cbts_cuda_simulate_launch(char const* kernel_name, void* stream)
{
    char buf[CBTS_MAX_SYM_LEN];
    snprintf(buf, sizeof(buf), "cuda_kernel:%s", kernel_name ? kernel_name : "");
    cbts_note_launch(buf, stream);
}

__attribute__((visibility("default"))) void cbts_cuda_simulate_stream_end_capture(void* stream, void* graph)
{
    pthread_mutex_lock(&g_mu);
    void* key = stream ? stream : (void*) 1;
    cbts_kernel_bag_t* s_bag = cbts_find_or_alloc_bag(g_capturing_streams, CBTS_MAX_STREAMS, key, 0);
    if (s_bag && graph)
    {
        cbts_kernel_bag_t* g_bag = cbts_find_or_alloc_bag(g_graphs, CBTS_MAX_GRAPHS, graph, 1);
        if (g_bag)
        {
            g_bag->count = s_bag->count;
            memcpy(g_bag->kernels, s_bag->kernels, s_bag->count * CBTS_MAX_SYM_LEN);
        }
    }
    if (s_bag)
    {
        s_bag->handle = NULL;
        s_bag->count = 0;
    }
    pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) void cbts_cuda_simulate_graph_instantiate(void* graph_exec, void* graph)
{
    pthread_mutex_lock(&g_mu);
    cbts_kernel_bag_t* g_bag = cbts_find_or_alloc_bag(g_graphs, CBTS_MAX_GRAPHS, graph, 0);
    if (g_bag && graph_exec)
    {
        cbts_kernel_bag_t* e_bag = cbts_find_or_alloc_bag(g_graph_execs, CBTS_MAX_GRAPHS, graph_exec, 1);
        if (e_bag)
        {
            e_bag->count = g_bag->count;
            memcpy(e_bag->kernels, g_bag->kernels, g_bag->count * CBTS_MAX_SYM_LEN);
        }
    }
    pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) void cbts_cuda_simulate_graph_launch(void* graph_exec)
{
    pthread_mutex_lock(&g_mu);
    cbts_kernel_bag_t* e_bag = cbts_find_or_alloc_bag(g_graph_execs, CBTS_MAX_GRAPHS, graph_exec, 0);
    if (e_bag)
    {
        for (size_t i = 0; i < e_bag->count; ++i)
        {
            cbts_insert_pending_locked(e_bag->kernels[i]);
        }
    }
    pthread_mutex_unlock(&g_mu);
}

/* --- Real LD_PRELOAD CUDA Runtime & Driver interceptors --- */

__attribute__((visibility("default"))) void cbts_cuda_simulate_graph_destroy(void* graph)
{
    if (!graph)
    {
        return;
    }
    pthread_mutex_lock(&g_mu);
    cbts_check_fork_locked();
    cbts_kernel_bag_t* bag = cbts_find_or_alloc_bag(g_graphs, CBTS_MAX_GRAPHS, graph, 0);
    if (bag)
    {
        bag->handle = NULL;
        bag->count = 0;
    }
    pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) void cbts_cuda_simulate_graph_exec_destroy(void* graph_exec)
{
    if (!graph_exec)
    {
        return;
    }
    pthread_mutex_lock(&g_mu);
    cbts_check_fork_locked();
    cbts_kernel_bag_t* bag = cbts_find_or_alloc_bag(g_graph_execs, CBTS_MAX_GRAPHS, graph_exec, 0);
    if (bag)
    {
        bag->handle = NULL;
        bag->count = 0;
    }
    pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) cudaError_t cudaLaunchKernel(
    void const* func, cbts_dim3_t gridDim, cbts_dim3_t blockDim, void** args, size_t sharedMem, cudaStream_t stream)
{
    typedef cudaError_t (*real_fn_t)(void const*, cbts_dim3_t, cbts_dim3_t, void**, size_t, cudaStream_t);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaLaunchKernel");
    }
    char sym[CBTS_MAX_SYM_LEN];
    cbts_resolve_host_func(func, sym, sizeof(sym));
    cbts_note_launch(sym, stream);
    return real_fn ? real_fn(func, gridDim, blockDim, args, sharedMem, stream) : 0;
}

__attribute__((visibility("default"))) cudaError_t cudaLaunchKernel_ptsz(
    void const* func, cbts_dim3_t gridDim, cbts_dim3_t blockDim, void** args, size_t sharedMem, cudaStream_t stream)
{
    typedef cudaError_t (*real_fn_t)(void const*, cbts_dim3_t, cbts_dim3_t, void**, size_t, cudaStream_t);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaLaunchKernel_ptsz");
    }
    char sym[CBTS_MAX_SYM_LEN];
    cbts_resolve_host_func(func, sym, sizeof(sym));
    cbts_note_launch(sym, stream);
    return real_fn ? real_fn(func, gridDim, blockDim, args, sharedMem, stream) : 0;
}

/* CUDA 12+/13 triple-chevron `<<<grid, block, smem, stream>>>` non-legacy launch ABI (`cudaKernel_t`). */
__attribute__((visibility("default"))) cudaError_t __cudaLaunchKernel(
    void* kernel, cbts_dim3_t gridDim, cbts_dim3_t blockDim, void** args, size_t sharedMem, cudaStream_t stream)
{
    typedef cudaError_t (*real_fn_t)(void*, cbts_dim3_t, cbts_dim3_t, void**, size_t, cudaStream_t);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "__cudaLaunchKernel");
    }
    char sym[CBTS_MAX_SYM_LEN];
    cbts_resolve_cuda_kernel_obj(kernel, sym, sizeof(sym));
    cbts_note_launch(sym, stream);
    return real_fn ? real_fn(kernel, gridDim, blockDim, args, sharedMem, stream) : 0;
}

__attribute__((visibility("default"))) cudaError_t __cudaLaunchKernel_ptsz(
    void* kernel, cbts_dim3_t gridDim, cbts_dim3_t blockDim, void** args, size_t sharedMem, cudaStream_t stream)
{
    typedef cudaError_t (*real_fn_t)(void*, cbts_dim3_t, cbts_dim3_t, void**, size_t, cudaStream_t);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "__cudaLaunchKernel_ptsz");
    }
    char sym[CBTS_MAX_SYM_LEN];
    cbts_resolve_cuda_kernel_obj(kernel, sym, sizeof(sym));
    cbts_note_launch(sym, stream);
    return real_fn ? real_fn(kernel, gridDim, blockDim, args, sharedMem, stream) : 0;
}

__attribute__((visibility("default"))) cudaError_t cudaLaunchKernelExC(
    cbts_cudaLaunchConfig_t const* config, void const* func, void** args)
{
    typedef cudaError_t (*real_fn_t)(cbts_cudaLaunchConfig_t const*, void const*, void**);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaLaunchKernelExC");
    }
    char sym[CBTS_MAX_SYM_LEN];
    cbts_resolve_host_func(func, sym, sizeof(sym));
    cbts_note_launch(sym, config ? config->stream : NULL);
    return real_fn ? real_fn(config, func, args) : 0;
}

__attribute__((visibility("default"))) cudaError_t cudaLaunchKernelExC_ptsz(
    cbts_cudaLaunchConfig_t const* config, void const* func, void** args)
{
    typedef cudaError_t (*real_fn_t)(cbts_cudaLaunchConfig_t const*, void const*, void**);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaLaunchKernelExC_ptsz");
    }
    char sym[CBTS_MAX_SYM_LEN];
    cbts_resolve_host_func(func, sym, sizeof(sym));
    cbts_note_launch(sym, config ? config->stream : NULL);
    return real_fn ? real_fn(config, func, args) : 0;
}

__attribute__((visibility("default"))) CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX,
    unsigned int gridDimY, unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream, void** kernelParams, void** extra)
{
    typedef CUresult (*real_fn_t)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, CUstream, void**, void**);
    if (!g_real_cuLaunchKernel)
    {
        g_real_cuLaunchKernel = (real_fn_t) dlsym(RTLD_NEXT, "cuLaunchKernel");
    }
    char sym[CBTS_MAX_SYM_LEN];
    cbts_resolve_driver_func(f, sym, sizeof(sym));
    cbts_note_launch(sym, hStream);
    return g_real_cuLaunchKernel ? g_real_cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY,
               blockDimZ, sharedMemBytes, hStream, kernelParams, extra)
                                 : 0;
}

__attribute__((visibility("default"))) CUresult cuLaunchKernelEx(
    cbts_CUlaunchConfig_t const* config, CUfunction f, void** kernelParams, void** extra)
{
    if (!g_real_cuLaunchKernelEx)
    {
        g_real_cuLaunchKernelEx = (cbts_cuLaunchKernelEx_fn) dlsym(RTLD_NEXT, "cuLaunchKernelEx");
    }
    char sym[CBTS_MAX_SYM_LEN];
    cbts_resolve_driver_func(f, sym, sizeof(sym));
    cbts_note_launch(sym, config ? config->hStream : NULL);
    return g_real_cuLaunchKernelEx ? g_real_cuLaunchKernelEx(config, f, kernelParams, extra) : 0;
}

__attribute__((visibility("default"))) cudaError_t cudaStreamBeginCapture(cudaStream_t stream, int mode)
{
    typedef cudaError_t (*real_fn_t)(cudaStream_t, int);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaStreamBeginCapture");
    }
    cudaError_t rc = real_fn ? real_fn(stream, mode) : 0;
    if (rc == 0)
    {
        cbts_cuda_simulate_stream_begin_capture(stream);
    }
    return rc;
}

__attribute__((visibility("default"))) cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph)
{
    typedef cudaError_t (*real_fn_t)(cudaStream_t, cudaGraph_t*);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaStreamEndCapture");
    }
    cudaError_t rc = real_fn ? real_fn(stream, pGraph) : 0;
    if (rc == 0 && pGraph)
    {
        cbts_cuda_simulate_stream_end_capture(stream, *pGraph);
    }
    return rc;
}

__attribute__((visibility("default"))) cudaError_t cudaGraphInstantiate(
    cudaGraphExec_t* pGraphExec, cudaGraph_t graph, void* pErrorNode, char* pLogBuffer, size_t bufferSize)
{
    typedef cudaError_t (*real_fn_t)(cudaGraphExec_t*, cudaGraph_t, void*, char*, size_t);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaGraphInstantiate");
    }
    cudaError_t rc = real_fn ? real_fn(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize) : 0;
    if (rc == 0 && pGraphExec)
    {
        cbts_cuda_simulate_graph_instantiate(*pGraphExec, graph);
    }
    return rc;
}

__attribute__((visibility("default"))) cudaError_t cudaGraphInstantiateWithFlags(
    cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long flags)
{
    typedef cudaError_t (*real_fn_t)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaGraphInstantiateWithFlags");
    }
    cudaError_t rc = real_fn ? real_fn(pGraphExec, graph, flags) : 0;
    if (rc == 0 && pGraphExec)
    {
        cbts_cuda_simulate_graph_instantiate(*pGraphExec, graph);
    }
    return rc;
}

__attribute__((visibility("default"))) cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream)
{
    typedef cudaError_t (*real_fn_t)(cudaGraphExec_t, cudaStream_t);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaGraphLaunch");
    }
    cbts_cuda_simulate_graph_launch(graphExec);
    return real_fn ? real_fn(graphExec, stream) : 0;
}

__attribute__((visibility("default"))) cudaError_t cudaGraphLaunch_ptsz(cudaGraphExec_t graphExec, cudaStream_t stream)
{
    typedef cudaError_t (*real_fn_t)(cudaGraphExec_t, cudaStream_t);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaGraphLaunch_ptsz");
    }
    cbts_cuda_simulate_graph_launch(graphExec);
    return real_fn ? real_fn(graphExec, stream) : 0;
}

__attribute__((visibility("default"))) CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream)
{
    if (!g_real_cuGraphLaunch)
    {
        g_real_cuGraphLaunch = (cbts_cuGraphLaunch_fn) dlsym(RTLD_NEXT, "cuGraphLaunch");
    }
    cbts_cuda_simulate_graph_launch(hGraphExec);
    return g_real_cuGraphLaunch ? g_real_cuGraphLaunch(hGraphExec, hStream) : 0;
}

__attribute__((visibility("default"))) CUresult cuStreamBeginCapture_v2(CUstream hStream, int mode)
{
    if (!g_real_cuStreamBeginCapture)
    {
        g_real_cuStreamBeginCapture = (cbts_cuStreamBeginCapture_fn) dlsym(RTLD_NEXT, "cuStreamBeginCapture_v2");
        if (!g_real_cuStreamBeginCapture)
        {
            g_real_cuStreamBeginCapture = (cbts_cuStreamBeginCapture_fn) dlsym(RTLD_NEXT, "cuStreamBeginCapture");
        }
    }
    CUresult rc = g_real_cuStreamBeginCapture ? g_real_cuStreamBeginCapture(hStream, mode) : 0;
    if (rc == 0)
    {
        cbts_cuda_simulate_stream_begin_capture(hStream);
    }
    return rc;
}

__attribute__((visibility("default"))) CUresult cuStreamEndCapture(CUstream hStream, CUgraph* phGraph)
{
    if (!g_real_cuStreamEndCapture)
    {
        g_real_cuStreamEndCapture = (cbts_cuStreamEndCapture_fn) dlsym(RTLD_NEXT, "cuStreamEndCapture");
    }
    CUresult rc = g_real_cuStreamEndCapture ? g_real_cuStreamEndCapture(hStream, phGraph) : 0;
    if (rc == 0 && phGraph)
    {
        cbts_cuda_simulate_stream_end_capture(hStream, *phGraph);
    }
    return rc;
}

__attribute__((visibility("default"))) CUresult cuGraphInstantiateWithFlags(
    CUgraphExec* phGraphExec, CUgraph hGraph, unsigned long long flags)
{
    if (!g_real_cuGraphInstantiateWithFlags)
    {
        g_real_cuGraphInstantiateWithFlags
            = (cbts_cuGraphInstantiate_fn) dlsym(RTLD_NEXT, "cuGraphInstantiateWithFlags");
    }
    CUresult rc
        = g_real_cuGraphInstantiateWithFlags ? g_real_cuGraphInstantiateWithFlags(phGraphExec, hGraph, flags) : 0;
    if (rc == 0 && phGraphExec)
    {
        cbts_cuda_simulate_graph_instantiate(*phGraphExec, hGraph);
    }
    return rc;
}

__attribute__((visibility("default"))) CUresult cuGraphInstantiate(
    CUgraphExec* phGraphExec, CUgraph hGraph, void* phErrorNode, char* logBuffer, size_t bufferSize)
{
    if (!g_real_cuGraphInstantiateLegacy)
    {
        g_real_cuGraphInstantiateLegacy = (cbts_cuGraphInstantiateLegacy_fn) dlsym(RTLD_NEXT, "cuGraphInstantiate");
    }
    CUresult rc = g_real_cuGraphInstantiateLegacy
        ? g_real_cuGraphInstantiateLegacy(phGraphExec, hGraph, phErrorNode, logBuffer, bufferSize)
        : 0;
    if (rc == 0 && phGraphExec)
    {
        cbts_cuda_simulate_graph_instantiate(*phGraphExec, hGraph);
    }
    return rc;
}

__attribute__((visibility("default"))) cudaError_t cudaGraphAddKernelNode(void** pGraphNode, cudaGraph_t graph,
    void const* pDependencies, size_t numDependencies, cbts_cudaKernelNodeParams_t const* pNodeParams)
{
    typedef cudaError_t (*real_fn_t)(void**, cudaGraph_t, void const*, size_t, cbts_cudaKernelNodeParams_t const*);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaGraphAddKernelNode");
    }
    if (graph && pNodeParams && pNodeParams->func)
    {
        char sym[CBTS_MAX_SYM_LEN];
        cbts_resolve_host_func(pNodeParams->func, sym, sizeof(sym));
        if (sym[0])
        {
            pthread_mutex_lock(&g_mu);
            cbts_check_fork_locked();
            cbts_kernel_bag_t* g_bag = cbts_find_or_alloc_bag(g_graphs, CBTS_MAX_GRAPHS, graph, 1);
            if (g_bag)
            {
                cbts_bag_append(g_bag, sym);
            }
            pthread_mutex_unlock(&g_mu);
        }
    }
    return real_fn ? real_fn(pGraphNode, graph, pDependencies, numDependencies, pNodeParams) : 0;
}

__attribute__((visibility("default"))) cudaError_t cudaGraphAddChildGraphNode(
    void** pGraphNode, cudaGraph_t graph, void const* pDependencies, size_t numDependencies, cudaGraph_t childGraph)
{
    typedef cudaError_t (*real_fn_t)(void**, cudaGraph_t, void const*, size_t, cudaGraph_t);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaGraphAddChildGraphNode");
    }
    if (graph && childGraph)
    {
        pthread_mutex_lock(&g_mu);
        cbts_check_fork_locked();
        cbts_kernel_bag_t* c_bag = cbts_find_or_alloc_bag(g_graphs, CBTS_MAX_GRAPHS, childGraph, 0);
        if (c_bag)
        {
            cbts_kernel_bag_t* p_bag = cbts_find_or_alloc_bag(g_graphs, CBTS_MAX_GRAPHS, graph, 1);
            if (p_bag)
            {
                for (size_t i = 0; i < c_bag->count; ++i)
                {
                    cbts_bag_append(p_bag, c_bag->kernels[i]);
                }
            }
        }
        pthread_mutex_unlock(&g_mu);
    }
    return real_fn ? real_fn(pGraphNode, graph, pDependencies, numDependencies, childGraph) : 0;
}

static void cbts_record_driver_graph_node(CUgraph hGraph, void const* nodeParams, int is_v2)
{
    if (!hGraph || !nodeParams)
    {
        return;
    }
    cbts_CUkernelNodeParamsV2_t const* p = (cbts_CUkernelNodeParamsV2_t const*) nodeParams;
    void* handle = p->func ? p->func : (is_v2 ? p->kern : NULL);
    if (!handle)
    {
        return;
    }
    char sym[CBTS_MAX_SYM_LEN];
    cbts_resolve_driver_func(handle, sym, sizeof(sym));
    if (sym[0])
    {
        pthread_mutex_lock(&g_mu);
        cbts_check_fork_locked();
        cbts_kernel_bag_t* g_bag = cbts_find_or_alloc_bag(g_graphs, CBTS_MAX_GRAPHS, hGraph, 1);
        if (g_bag)
        {
            cbts_bag_append(g_bag, sym);
        }
        pthread_mutex_unlock(&g_mu);
    }
}

__attribute__((visibility("default"))) CUresult cuGraphAddKernelNode(
    void** phGraphNode, CUgraph hGraph, void const* dependencies, size_t numDependencies, void const* nodeParams)
{
    if (!g_real_cuGraphAddKernelNode)
    {
        g_real_cuGraphAddKernelNode = (cbts_cuGraphAddKernelNode_fn) dlsym(RTLD_NEXT, "cuGraphAddKernelNode");
    }
    cbts_record_driver_graph_node(hGraph, nodeParams, 0);
    return g_real_cuGraphAddKernelNode
        ? g_real_cuGraphAddKernelNode(phGraphNode, hGraph, dependencies, numDependencies, nodeParams)
        : 0;
}

__attribute__((visibility("default"))) CUresult cuGraphAddKernelNode_v2(
    void** phGraphNode, CUgraph hGraph, void const* dependencies, size_t numDependencies, void const* nodeParams)
{
    if (!g_real_cuGraphAddKernelNodeV2)
    {
        g_real_cuGraphAddKernelNodeV2 = (cbts_cuGraphAddKernelNode_fn) dlsym(RTLD_NEXT, "cuGraphAddKernelNode_v2");
    }
    cbts_record_driver_graph_node(hGraph, nodeParams, 1);
    return g_real_cuGraphAddKernelNodeV2
        ? g_real_cuGraphAddKernelNodeV2(phGraphNode, hGraph, dependencies, numDependencies, nodeParams)
        : 0;
}

typedef CUresult (*cbts_cuGraphExecUpdate_fn)(CUgraphExec, CUgraph, void*, void*);
typedef CUresult (*cbts_cuGraphExecUpdateV2_fn)(CUgraphExec, CUgraph, void*);
typedef CUresult (*cbts_cuGraphDestroy_fn)(CUgraph);
typedef CUresult (*cbts_cuGraphExecDestroy_fn)(CUgraphExec);

static cbts_cuGraphExecUpdate_fn g_real_cuGraphExecUpdate = NULL;
static cbts_cuGraphExecUpdateV2_fn g_real_cuGraphExecUpdateV2 = NULL;
static cbts_cuGraphDestroy_fn g_real_cuGraphDestroy = NULL;
static cbts_cuGraphExecDestroy_fn g_real_cuGraphExecDestroy = NULL;

__attribute__((visibility("default"))) cudaError_t cudaGraphExecUpdate(
    cudaGraphExec_t hGraphExec, cudaGraph_t hGraph, void* hErrorNode_out, void* updateResult_out)
{
    typedef cudaError_t (*real_fn_t)(cudaGraphExec_t, cudaGraph_t, void*, void*);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaGraphExecUpdate");
    }
    cudaError_t rc = real_fn ? real_fn(hGraphExec, hGraph, hErrorNode_out, updateResult_out) : 0;
    if (rc == 0 && hGraphExec && hGraph)
    {
        cbts_cuda_simulate_graph_instantiate(hGraphExec, hGraph);
    }
    return rc;
}

__attribute__((visibility("default"))) cudaError_t cudaGraphExecUpdate_v2(
    cudaGraphExec_t hGraphExec, cudaGraph_t hGraph, void* resultInfo)
{
    typedef cudaError_t (*real_fn_t)(cudaGraphExec_t, cudaGraph_t, void*);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaGraphExecUpdate_v2");
    }
    cudaError_t rc = real_fn ? real_fn(hGraphExec, hGraph, resultInfo) : 0;
    if (rc == 0 && hGraphExec && hGraph)
    {
        cbts_cuda_simulate_graph_instantiate(hGraphExec, hGraph);
    }
    return rc;
}

__attribute__((visibility("default"))) CUresult cuGraphExecUpdate(
    CUgraphExec hGraphExec, CUgraph hGraph, void* hErrorNode_out, void* updateResult_out)
{
    if (!g_real_cuGraphExecUpdate)
    {
        g_real_cuGraphExecUpdate = (cbts_cuGraphExecUpdate_fn) dlsym(RTLD_NEXT, "cuGraphExecUpdate");
    }
    CUresult rc
        = g_real_cuGraphExecUpdate ? g_real_cuGraphExecUpdate(hGraphExec, hGraph, hErrorNode_out, updateResult_out) : 0;
    if (rc == 0 && hGraphExec && hGraph)
    {
        cbts_cuda_simulate_graph_instantiate(hGraphExec, hGraph);
    }
    return rc;
}

__attribute__((visibility("default"))) CUresult cuGraphExecUpdate_v2(
    CUgraphExec hGraphExec, CUgraph hGraph, void* resultInfo)
{
    if (!g_real_cuGraphExecUpdateV2)
    {
        g_real_cuGraphExecUpdateV2 = (cbts_cuGraphExecUpdateV2_fn) dlsym(RTLD_NEXT, "cuGraphExecUpdate_v2");
    }
    CUresult rc = g_real_cuGraphExecUpdateV2 ? g_real_cuGraphExecUpdateV2(hGraphExec, hGraph, resultInfo) : 0;
    if (rc == 0 && hGraphExec && hGraph)
    {
        cbts_cuda_simulate_graph_instantiate(hGraphExec, hGraph);
    }
    return rc;
}

__attribute__((visibility("default"))) cudaError_t cudaGraphDestroy(cudaGraph_t graph)
{
    typedef cudaError_t (*real_fn_t)(cudaGraph_t);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaGraphDestroy");
    }
    cbts_cuda_simulate_graph_destroy(graph);
    return real_fn ? real_fn(graph) : 0;
}

__attribute__((visibility("default"))) cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec)
{
    typedef cudaError_t (*real_fn_t)(cudaGraphExec_t);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cudaGraphExecDestroy");
    }
    cbts_cuda_simulate_graph_exec_destroy(graphExec);
    return real_fn ? real_fn(graphExec) : 0;
}

__attribute__((visibility("default"))) CUresult cuGraphDestroy(CUgraph hGraph)
{
    if (!g_real_cuGraphDestroy)
    {
        g_real_cuGraphDestroy = (cbts_cuGraphDestroy_fn) dlsym(RTLD_NEXT, "cuGraphDestroy");
    }
    cbts_cuda_simulate_graph_destroy(hGraph);
    return g_real_cuGraphDestroy ? g_real_cuGraphDestroy(hGraph) : 0;
}

__attribute__((visibility("default"))) CUresult cuGraphExecDestroy(CUgraphExec hGraphExec)
{
    if (!g_real_cuGraphExecDestroy)
    {
        g_real_cuGraphExecDestroy = (cbts_cuGraphExecDestroy_fn) dlsym(RTLD_NEXT, "cuGraphExecDestroy");
    }
    cbts_cuda_simulate_graph_exec_destroy(hGraphExec);
    return g_real_cuGraphExecDestroy ? g_real_cuGraphExecDestroy(hGraphExec) : 0;
}

/*
 * Intercept `cuGetProcAddress` and `cuGetProcAddress_v2`: `libcudart_static.a`
 * (`CMAKE_CUDA_RUNTIME_LIBRARY=Static` in CUDA 11.3–13.x) resolves driver launch
 * and graph entry points via `cuGetProcAddress*` rather than dynamic PLT calls.
 */
static void cbts_interpose_driver_proc(char const* symbol, void** pfn)
{
    if (!symbol || !pfn || !*pfn)
    {
        return;
    }
    if (strcmp(symbol, "cuFuncGetName") == 0)
    {
        if (!g_real_cuFuncGetName)
        {
            g_real_cuFuncGetName = (cbts_cuFuncGetName_fn) (*pfn);
        }
    }
    else if (strcmp(symbol, "cuKernelGetName") == 0)
    {
        if (!g_real_cuKernelGetName)
        {
            g_real_cuKernelGetName = (cbts_cuFuncGetName_fn) (*pfn);
        }
    }
    else if (strcmp(symbol, "cuLaunchKernel") == 0 || strcmp(symbol, "cuLaunchKernel_ptsz") == 0)
    {
        if (*pfn != (void*) &cuLaunchKernel)
        {
            g_real_cuLaunchKernel = (cbts_cuLaunchKernel_fn) (*pfn);
        }
        *pfn = (void*) &cuLaunchKernel;
    }
    else if (strcmp(symbol, "cuLaunchKernelEx") == 0 || strcmp(symbol, "cuLaunchKernelEx_ptsz") == 0)
    {
        if (*pfn != (void*) &cuLaunchKernelEx)
        {
            g_real_cuLaunchKernelEx = (cbts_cuLaunchKernelEx_fn) (*pfn);
        }
        *pfn = (void*) &cuLaunchKernelEx;
    }
    else if (strcmp(symbol, "cuStreamBeginCapture") == 0 || strcmp(symbol, "cuStreamBeginCapture_v2") == 0
        || strcmp(symbol, "cuStreamBeginCapture_ptsz") == 0)
    {
        if (*pfn != (void*) &cuStreamBeginCapture_v2)
        {
            g_real_cuStreamBeginCapture = (cbts_cuStreamBeginCapture_fn) (*pfn);
        }
        *pfn = (void*) &cuStreamBeginCapture_v2;
    }
    else if (strcmp(symbol, "cuStreamEndCapture") == 0 || strcmp(symbol, "cuStreamEndCapture_ptsz") == 0)
    {
        if (*pfn != (void*) &cuStreamEndCapture)
        {
            g_real_cuStreamEndCapture = (cbts_cuStreamEndCapture_fn) (*pfn);
        }
        *pfn = (void*) &cuStreamEndCapture;
    }
    else if (strcmp(symbol, "cuGraphInstantiateWithFlags") == 0)
    {
        if (*pfn != (void*) &cuGraphInstantiateWithFlags)
        {
            g_real_cuGraphInstantiateWithFlags = (cbts_cuGraphInstantiate_fn) (*pfn);
        }
        *pfn = (void*) &cuGraphInstantiateWithFlags;
    }
    else if (strcmp(symbol, "cuGraphInstantiate") == 0)
    {
        if (*pfn != (void*) &cuGraphInstantiate)
        {
            g_real_cuGraphInstantiateLegacy = (cbts_cuGraphInstantiateLegacy_fn) (*pfn);
        }
        *pfn = (void*) &cuGraphInstantiate;
    }
    else if (strcmp(symbol, "cuGraphLaunch") == 0 || strcmp(symbol, "cuGraphLaunch_ptsz") == 0)
    {
        if (*pfn != (void*) &cuGraphLaunch)
        {
            g_real_cuGraphLaunch = (cbts_cuGraphLaunch_fn) (*pfn);
        }
        *pfn = (void*) &cuGraphLaunch;
    }
    else if (strcmp(symbol, "cuGraphAddKernelNode_v2") == 0)
    {
        if (*pfn != (void*) &cuGraphAddKernelNode_v2)
        {
            g_real_cuGraphAddKernelNodeV2 = (cbts_cuGraphAddKernelNode_fn) (*pfn);
        }
        *pfn = (void*) &cuGraphAddKernelNode_v2;
    }
    else if (strcmp(symbol, "cuGraphAddKernelNode") == 0)
    {
        if (*pfn != (void*) &cuGraphAddKernelNode)
        {
            g_real_cuGraphAddKernelNode = (cbts_cuGraphAddKernelNode_fn) (*pfn);
        }
        *pfn = (void*) &cuGraphAddKernelNode;
    }
    else if (strcmp(symbol, "cuGraphExecUpdate_v2") == 0)
    {
        if (*pfn != (void*) &cuGraphExecUpdate_v2)
        {
            g_real_cuGraphExecUpdateV2 = (cbts_cuGraphExecUpdateV2_fn) (*pfn);
        }
        *pfn = (void*) &cuGraphExecUpdate_v2;
    }
    else if (strcmp(symbol, "cuGraphExecUpdate") == 0)
    {
        if (*pfn != (void*) &cuGraphExecUpdate)
        {
            g_real_cuGraphExecUpdate = (cbts_cuGraphExecUpdate_fn) (*pfn);
        }
        *pfn = (void*) &cuGraphExecUpdate;
    }
    else if (strcmp(symbol, "cuGraphDestroy") == 0)
    {
        if (*pfn != (void*) &cuGraphDestroy)
        {
            g_real_cuGraphDestroy = (cbts_cuGraphDestroy_fn) (*pfn);
        }
        *pfn = (void*) &cuGraphDestroy;
    }
    else if (strcmp(symbol, "cuGraphExecDestroy") == 0)
    {
        if (*pfn != (void*) &cuGraphExecDestroy)
        {
            g_real_cuGraphExecDestroy = (cbts_cuGraphExecDestroy_fn) (*pfn);
        }
        *pfn = (void*) &cuGraphExecDestroy;
    }
}

__attribute__((visibility("default"))) CUresult cuGetProcAddress(
    char const* symbol, void** pfn, int cudaVersion, uint64_t flags)
{
    typedef CUresult (*real_fn_t)(char const*, void**, int, uint64_t);
    typedef CUresult (*real_v2_fn_t)(char const*, void**, int, uint64_t, void*);
    static real_fn_t real_fn = NULL;
    static real_v2_fn_t real_v2 = NULL;
    if (!real_fn && !real_v2)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cuGetProcAddress");
        if (!real_fn)
        {
            real_v2 = (real_v2_fn_t) dlsym(RTLD_NEXT, "cuGetProcAddress_v2");
        }
    }
    CUresult rc = 1;
    if (real_fn)
    {
        if (!g_real_cuFuncGetName)
        {
            void* tmp = NULL;
            if (real_fn("cuFuncGetName", &tmp, cudaVersion, flags) == 0 && tmp)
            {
                g_real_cuFuncGetName = (cbts_cuFuncGetName_fn) tmp;
            }
        }
        if (!g_real_cuKernelGetName)
        {
            void* tmp = NULL;
            if (real_fn("cuKernelGetName", &tmp, cudaVersion, flags) == 0 && tmp)
            {
                g_real_cuKernelGetName = (cbts_cuFuncGetName_fn) tmp;
            }
        }
        rc = real_fn(symbol, pfn, cudaVersion, flags);
    }
    else if (real_v2)
    {
        if (!g_real_cuFuncGetName)
        {
            void* tmp = NULL;
            if (real_v2("cuFuncGetName", &tmp, cudaVersion, flags, NULL) == 0 && tmp)
            {
                g_real_cuFuncGetName = (cbts_cuFuncGetName_fn) tmp;
            }
        }
        if (!g_real_cuKernelGetName)
        {
            void* tmp = NULL;
            if (real_v2("cuKernelGetName", &tmp, cudaVersion, flags, NULL) == 0 && tmp)
            {
                g_real_cuKernelGetName = (cbts_cuFuncGetName_fn) tmp;
            }
        }
        rc = real_v2(symbol, pfn, cudaVersion, flags, NULL);
    }
    if (rc == 0)
    {
        cbts_interpose_driver_proc(symbol, pfn);
    }
    return rc;
}

__attribute__((visibility("default"))) CUresult cuGetProcAddress_v2(
    char const* symbol, void** pfn, int cudaVersion, uint64_t flags, void* symbolStatus)
{
    typedef CUresult (*real_fn_t)(char const*, void**, int, uint64_t, void*);
    static real_fn_t real_fn = NULL;
    if (!real_fn)
    {
        real_fn = (real_fn_t) dlsym(RTLD_NEXT, "cuGetProcAddress_v2");
    }
    if (real_fn)
    {
        if (!g_real_cuFuncGetName)
        {
            void* tmp = NULL;
            if (real_fn("cuFuncGetName", &tmp, cudaVersion, flags, NULL) == 0 && tmp)
            {
                g_real_cuFuncGetName = (cbts_cuFuncGetName_fn) tmp;
            }
        }
        if (!g_real_cuKernelGetName)
        {
            void* tmp = NULL;
            if (real_fn("cuKernelGetName", &tmp, cudaVersion, flags, NULL) == 0 && tmp)
            {
                g_real_cuKernelGetName = (cbts_cuFuncGetName_fn) tmp;
            }
        }
    }
    CUresult rc = real_fn ? real_fn(symbol, pfn, cudaVersion, flags, symbolStatus) : 1;
    if (rc == 0)
    {
        cbts_interpose_driver_proc(symbol, pfn);
    }
    return rc;
}

/*
 * Process-exit spooler for non-Python child binaries (GoogleTest executables,
 * C++ MPI `executorWorker`, etc.) where `PyStartTracker` never drained `g_pending`.
 */
__attribute__((destructor)) static void cbts_cuda_flush_unclaimed_spool(void)
{
    char const* spool_dir = getenv("CBTS_NATIVE_SPOOL_DIR");
    char const* test_id = getenv("CBTS_TEST_ID");
    if (!spool_dir || !spool_dir[0] || !test_id || !test_id[0])
    {
        return;
    }
    char const* stage = getenv("CBTS_STAGE");
    if (!stage)
    {
        stage = "stage";
    }

    pthread_mutex_lock(&g_mu);
    cbts_check_fork_locked();
    if (g_pending_count == 0 && !g_overflow_taint)
    {
        pthread_mutex_unlock(&g_mu);
        return;
    }
    pid_t pid = getpid();
    unsigned long tag = (unsigned long) (uintptr_t) &g_pending_count;
    char tmp_path[4096];
    char final_path[4096];
    snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp-cbtsnative.%d.%lx", spool_dir, (int) pid, tag);
    snprintf(final_path, sizeof(final_path), "%s/.cbtsnative.%d.%lx.spool", spool_dir, (int) pid, tag);
    FILE* fp = fopen(tmp_path, "w");
    if (fp)
    {
        fprintf(fp, "%s\n%s\n", stage, test_id);
        if (g_overflow_taint)
        {
            fprintf(fp, "__CBTS_OVERFLOW__\n");
            g_overflow_taint = 0;
        }
        for (size_t i = 0; i < CBTS_MAX_PENDING; ++i)
        {
            if (g_pending_used[i] && g_pending[i][0])
            {
                fprintf(fp, "%s\n", g_pending[i]);
                g_pending_used[i] = 0;
            }
        }
        g_pending_count = 0;
        fclose(fp);
        rename(tmp_path, final_path);
    }
    pthread_mutex_unlock(&g_mu);
}
