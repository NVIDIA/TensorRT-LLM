/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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
 *
 * CBTS LD_PRELOAD CUDA kernel & CUDA Graph replay attribution probe.
 *
 * Zero CUDA toolkit header build dependency: uses ABI-compatible opaque handle
 * typedefs so the shared library builds with any POSIX C11 compiler (`cc`/`gcc`).
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

typedef int cudaError_t, CUresult;
typedef void *cudaStream_t, *cudaEvent_t, *cudaGraph_t, *cudaGraphExec_t;
typedef void *CUfunction, *CUstream, *CUevent, *CUgraph, *CUgraphExec;

#define CBTS_CUDA_ERR_SYMBOL_NOT_FOUND 13
#define CBTS_CU_ERR_NOT_FOUND 500
#define CBTS_MISS_ERR(IS_DRV) ((IS_DRV) ? CBTS_CU_ERR_NOT_FOUND : CBTS_CUDA_ERR_SYMBOL_NOT_FOUND)
#define CBTS_GPA_FLAG_LEGACY_STREAM 0x1ULL
#define CBTS_GPA_FLAG_PTDS 0x2ULL
#define CBTS_NODE_TYPE_KERNEL 0
#define CBTS_NODE_TYPE_HOST 3
#define CBTS_NODE_TYPE_GRAPH 4
#define CBTS_NODE_TYPE_CONDITIONAL 13

typedef struct
{
    unsigned int x, y, z;
} cbts_dim3_t;

typedef struct
{
    cbts_dim3_t gridDim, blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    void* attrs;
    unsigned int numAttrs;
} cbts_cudaLaunchConfig_t;

typedef struct
{
    unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
    CUstream hStream;
    void* attrs;
    unsigned int numAttrs;
} cbts_CUlaunchConfig_t;

typedef struct
{
    void* func;
    cbts_dim3_t gridDim, blockDim;
    unsigned int sharedMemBytes;
    void **kernelParams, **extra;
} cbts_cudaKernelNodeParams_t;

typedef struct
{
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
    void **kernelParams, **extra;
} cbts_CUkernelNodeParamsV1_t;

typedef struct
{
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
    void **kernelParams, **extra, *kern, *ctx;
    unsigned char pad[64];
} cbts_CUkernelNodeParamsV2_t;

typedef struct
{
    int type, reserved0[3];

    union
    {
        long long reserved1[29];
        cbts_CUkernelNodeParamsV2_t kern;
        void* child_graph;
    } u;
} cbts_genericNodeParams_t;

typedef struct
{
    int result;
    void *errorNode, *errorFromNode;
} cbts_graphExecUpdateResultInfo_t;

#define CBTS_MAX_PENDING 32768
#define CBTS_MAX_SYM_LEN 1024
#define CBTS_MAX_STREAMS 256
#define CBTS_MAX_EVENTS 512
#define CBTS_MAX_GRAPHS 512
#define CBTS_MAX_GRAPH_KERNELS 1024
#define CBTS_MAX_RETAINED_LIBS 64

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic pid_t g_owner_pid = 0;
static atomic_int g_disabled = 0, g_drained_by_python = 0, g_overflow_taint = 0, g_loss_taint = 0;
static atomic_size_t g_pending_count = 0;
static _Atomic uint64_t g_drain_epoch = 1, g_spool_seq = 1;
static _Thread_local char g_tls_stream_anchor = 0;
static _Thread_local int g_in_cbts_dlsym = 0;

static char g_pending[CBTS_MAX_PENDING][CBTS_MAX_SYM_LEN];
static uint8_t g_pending_used[CBTS_MAX_PENDING];

typedef struct
{
    void *handle, *origin;
    int has_unknown;
    size_t count;
    char kernels[CBTS_MAX_GRAPH_KERNELS][CBTS_MAX_SYM_LEN];
} cbts_bag_t;

static cbts_bag_t g_capturing_streams[CBTS_MAX_STREAMS];
static cbts_bag_t g_captured_events[CBTS_MAX_EVENTS];
static cbts_bag_t g_graphs[CBTS_MAX_GRAPHS], g_graph_execs[CBTS_MAX_GRAPHS];

#define cbts_mark_overflow() atomic_store_explicit(&g_overflow_taint, 1, memory_order_release)
#define cbts_mark_loss()                                                                                               \
    (atomic_store_explicit(&g_loss_taint, 1, memory_order_release),                                                    \
        atomic_store_explicit(&g_overflow_taint, 1, memory_order_release))
#define cbts_bag_reset(B) memset((B), 0, offsetof(cbts_bag_t, kernels))

static void cbts_atfork_child(void)
{
    pthread_mutex_t fresh = PTHREAD_MUTEX_INITIALIZER;
    memcpy(&g_mu, &fresh, sizeof(g_mu));
    pthread_mutex_init(&g_mu, NULL);
    memset(g_pending_used, 0, sizeof(g_pending_used));
    memset(g_capturing_streams, 0, sizeof(g_capturing_streams));
    memset(g_captured_events, 0, sizeof(g_captured_events));
    memset(g_graphs, 0, sizeof(g_graphs));
    memset(g_graph_execs, 0, sizeof(g_graph_execs));
    atomic_store_explicit(&g_pending_count, 0, memory_order_relaxed);
    atomic_store_explicit(&g_overflow_taint, 0, memory_order_relaxed);
    atomic_store_explicit(&g_loss_taint, 0, memory_order_relaxed);
    atomic_store_explicit(&g_drained_by_python, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_drain_epoch, 1, memory_order_relaxed);
    atomic_store_explicit(&g_owner_pid, getpid(), memory_order_release);
}

__attribute__((constructor)) static void cbts_cuda_hook_ctor(void)
{
    pid_t expected = 0;
    atomic_compare_exchange_strong(&g_owner_pid, &expected, getpid());
    char const* dis = getenv("CBTS_DISABLE_CUDA_HOOK");
    if (dis && dis[0] && strcmp(dis, "0") != 0)
        atomic_store_explicit(&g_disabled, 1, memory_order_release);
    pthread_atfork(NULL, NULL, cbts_atfork_child);
}

static int cbts_is_active_owner(void)
{
    if (atomic_load_explicit(&g_disabled, memory_order_acquire) != 0)
        return 0;
    pid_t cur = getpid(), owner = atomic_load_explicit(&g_owner_pid, memory_order_acquire);
    return (owner == 0 && atomic_compare_exchange_strong(&g_owner_pid, &owner, cur)) ? 1 : (owner == cur);
}

static void* cbts_normalize_stream_key(void* stream, int is_ptsz)
{
    if (stream == (void*) (uintptr_t) 1)
        return (void*) (uintptr_t) 1;
    if (stream == (void*) (uintptr_t) 2)
        return (void*) &g_tls_stream_anchor;
    return stream ? stream : (is_ptsz ? (void*) &g_tls_stream_anchor : (void*) (uintptr_t) 1);
}

/* --- Underlying `dlsym` & `RTLD_LOCAL`-aware symbol resolution with provider retention --- */

typedef void* (*cbts_dlsym_fn)(void*, char const*);
static _Atomic(void*) g_real_dlsym_ptr = NULL, g_self_fbase = NULL;
static _Atomic(void*) g_retained_libs[CBTS_MAX_RETAINED_LIBS];

__attribute__((visibility("default"))) void* dlsym(void* handle, char const* symbol);

static cbts_dlsym_fn cbts_get_real_dlsym(void)
{
    void* p = atomic_load_explicit(&g_real_dlsym_ptr, memory_order_acquire);
    if (!p)
    {
        static char const* const vers[]
            = {"GLIBC_2.34", "GLIBC_2.2.5", "GLIBC_2.17", "GLIBC_2.4", "GLIBC_2.3", "GLIBC_2.0"};
        void* scopes[2] = {RTLD_NEXT, RTLD_DEFAULT};
        for (size_t s = 0; s < 2 && !p; ++s)
            for (size_t i = 0; i < sizeof(vers) / sizeof(vers[0]) && !p; ++i)
            {
                void* cand = dlvsym(scopes[s], "dlsym", vers[i]);
                if (cand && cand != (void*) &dlsym)
                    p = cand;
            }
        if (p)
            atomic_store_explicit(&g_real_dlsym_ptr, p, memory_order_release);
    }
    cbts_dlsym_fn fn = NULL;
    memcpy(&fn, &p, sizeof(fn));
    return fn;
}

static void* cbts_real_dlsym(void* handle, char const* symbol)
{
    cbts_dlsym_fn fn = cbts_get_real_dlsym();
    return fn ? fn(handle, symbol) : NULL;
}

static void* cbts_get_self_fbase(void)
{
    void* base = atomic_load_explicit(&g_self_fbase, memory_order_acquire);
    Dl_info info;
    if (!base && dladdr((void const*) &cbts_get_self_fbase, &info) && info.dli_fbase)
    {
        base = info.dli_fbase;
        atomic_store_explicit(&g_self_fbase, base, memory_order_release);
    }
    return base;
}

static int cbts_is_self_addr(void const* addr)
{
    Dl_info info;
    void* self_base = addr ? cbts_get_self_fbase() : NULL;
    return (self_base && dladdr(addr, &info) && info.dli_fbase == self_base) ? 1 : 0;
}

static void cbts_retain_lib_handle(void* h)
{
    if (!h)
        return;
    for (size_t i = 0; i < CBTS_MAX_RETAINED_LIBS; ++i)
    {
        void* cur = atomic_load_explicit(&g_retained_libs[i], memory_order_acquire);
        if (!cur)
        {
            void* expected = NULL;
            if (atomic_compare_exchange_strong(&g_retained_libs[i], &expected, h))
                return;
            cur = expected;
        }
        if (cur == h)
        {
            dlclose(h);
            return;
        }
    }
}

typedef struct
{
    char const* sym;
    void *found_addr, *found_handle;
} cbts_phdr_search_t;

static int cbts_phdr_find_cb(struct dl_phdr_info* info, size_t size, void* data)
{
    (void) size;
    cbts_phdr_search_t* ctx = (cbts_phdr_search_t*) data;
    if (!info->dlpi_name || !info->dlpi_name[0] || (void*) info->dlpi_addr == cbts_get_self_fbase())
        return 0;
#ifdef RTLD_NOLOAD
    void* h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    if (h)
    {
        void* p = cbts_real_dlsym(h, ctx->sym);
        if (p && !cbts_is_self_addr(p))
        {
            ctx->found_addr = p;
            ctx->found_handle = h;
            return 1;
        }
        dlclose(h);
    }
#endif
    return 0;
}

static void* cbts_find_in_loaded_libs(char const* sym, int is_driver)
{
    if (!sym || !sym[0])
        return NULL;
    void* p = cbts_real_dlsym(RTLD_NEXT, sym);
    if (p && !cbts_is_self_addr(p))
    {
#ifdef RTLD_NOLOAD
        Dl_info info;
        if (dladdr(p, &info) && info.dli_fname && info.dli_fname[0])
            cbts_retain_lib_handle(dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD));
#endif
        return p;
    }
#ifdef RTLD_NOLOAD
    static char const* const drv_names[] = {"libcuda.so.1", "libcuda.so"};
    static char const* const rt_names[] = {"libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0", "libcudart.so"};
    char const* const* names = is_driver ? drv_names : rt_names;
    size_t n_names = is_driver ? (sizeof(drv_names) / sizeof(drv_names[0])) : (sizeof(rt_names) / sizeof(rt_names[0]));
    for (size_t i = 0; i < n_names; ++i)
    {
        void* h = dlopen(names[i], RTLD_LAZY | RTLD_NOLOAD);
        if (!h)
            continue;
        p = cbts_real_dlsym(h, sym);
        if (!p && is_driver && strcmp(sym, "cuGetProcAddress") != 0 && strcmp(sym, "cuGetProcAddress_v2") != 0)
        {
            void* gpa2_raw = cbts_real_dlsym(h, "cuGetProcAddress_v2");
            if (gpa2_raw && !cbts_is_self_addr(gpa2_raw))
            {
                CUresult (*gpa2)(char const*, void**, int, uint64_t, void*) = NULL;
                memcpy(&gpa2, &gpa2_raw, sizeof(gpa2));
                uint64_t fl = (strstr(sym, "_ptsz") != NULL) ? CBTS_GPA_FLAG_PTDS : 0ULL;
                char base_sym[128];
                char const *query_sym = sym, *ptsz_pos = strstr(sym, "_ptsz");
                if (ptsz_pos && ptsz_pos[5] == '\0' && (size_t) (ptsz_pos - sym) < sizeof(base_sym))
                {
                    size_t blen = (size_t) (ptsz_pos - sym);
                    memcpy(base_sym, sym, blen);
                    base_sym[blen] = '\0';
                    query_sym = base_sym;
                }
                void* tmp = NULL;
                if (gpa2(query_sym, &tmp, 12000, fl, NULL) == 0 && tmp && !cbts_is_self_addr(tmp))
                    p = tmp;
            }
        }
        if (p && !cbts_is_self_addr(p))
        {
            cbts_retain_lib_handle(h);
            return p;
        }
        dlclose(h);
    }
    cbts_phdr_search_t search = {sym, NULL, NULL};
    if (dl_iterate_phdr(cbts_phdr_find_cb, &search) && search.found_addr)
    {
        cbts_retain_lib_handle(search.found_handle);
        return search.found_addr;
    }
#else
    (void) is_driver;
#endif
    return NULL;
}

static void* cbts_resolve_slot(_Atomic(void*)* slot, char const* sym, int is_driver)
{
    void* p = atomic_load_explicit(slot, memory_order_acquire);
    if (!p && (p = cbts_find_in_loaded_libs(sym, is_driver)) != NULL)
    {
        void* expected = NULL;
        if (!atomic_compare_exchange_strong(slot, &expected, p))
            p = expected;
    }
    return p;
}

/* --- Kernel name & graph introspection function pointers --- */

static _Atomic(void*) g_real_cuFuncGetName_ptr = NULL, g_real_cuKernelGetName_ptr = NULL;
static _Atomic(void*) g_real_cudaGetKernel_ptr = NULL, g_real_cudaPeekAtLastError_ptr = NULL,
                      g_real_cudaGetLastError_ptr = NULL;
static _Atomic(void*) g_real_cuGraphGetNodes_ptr = NULL, g_real_cuGraphNodeGetType_ptr = NULL,
                      g_real_cuGraphKernelNodeGetParamsV2_ptr = NULL, g_real_cuGraphKernelNodeGetParamsV1_ptr = NULL,
                      g_real_cuGraphChildGraphNodeGetGraph_ptr = NULL;
static _Atomic(void*) g_real_cudaGraphGetNodes_ptr = NULL, g_real_cudaGraphNodeGetType_ptr = NULL,
                      g_real_cudaGraphKernelNodeGetParams_ptr = NULL, g_real_cudaGraphChildGraphNodeGetGraph_ptr = NULL;

typedef struct
{
    char const *dlsym_name, *gpa_name;
    int gpa_ver_rule;
    _Atomic(void*)* slot;
} cbts_drv_helper_desc_t;

static cbts_drv_helper_desc_t const g_drv_helpers[] = {
    {"cuFuncGetName", "cuFuncGetName", 11030, &g_real_cuFuncGetName_ptr},
    {"cuKernelGetName", "cuKernelGetName", 12000, &g_real_cuKernelGetName_ptr},
    {"cuGraphGetNodes", "cuGraphGetNodes", 11030, &g_real_cuGraphGetNodes_ptr},
    {"cuGraphNodeGetType", "cuGraphNodeGetType", 11030, &g_real_cuGraphNodeGetType_ptr},
    {"cuGraphKernelNodeGetParams_v2", "cuGraphKernelNodeGetParams", -12000, &g_real_cuGraphKernelNodeGetParamsV2_ptr},
    {"cuGraphKernelNodeGetParams", NULL, 0, &g_real_cuGraphKernelNodeGetParamsV1_ptr},
    {"cuGraphChildGraphNodeGetGraph", "cuGraphChildGraphNodeGetGraph", 11030,
        &g_real_cuGraphChildGraphNodeGetGraph_ptr},
};

static void cbts_store_if_null(_Atomic(void*)* slot, void* val)
{
    if (val && !cbts_is_self_addr(val))
    {
        void* expected = NULL;
        atomic_compare_exchange_strong(slot, &expected, val);
    }
}

static void cbts_format_kernel_sym(char const* name, char* out, size_t cap)
{
    if (!name || !name[0])
        return;
    int n = snprintf(out, cap, "cuda_kernel:%s", name);
    if (n < 0 || (size_t) n >= cap)
        cbts_mark_overflow();
}

static void cbts_resolve_drv_sym(void* obj, int kern_first, char* out, size_t cap)
{
    out[0] = '\0';
    if (!obj || !cbts_is_active_owner())
        return;
    cbts_resolve_slot(&g_real_cuFuncGetName_ptr, "cuFuncGetName", 1);
    cbts_resolve_slot(&g_real_cuKernelGetName_ptr, "cuKernelGetName", 1);
    _Atomic(void*)* order[2] = {kern_first ? &g_real_cuKernelGetName_ptr : &g_real_cuFuncGetName_ptr,
        kern_first ? &g_real_cuFuncGetName_ptr : &g_real_cuKernelGetName_ptr};
    for (int i = 0; i < 2; ++i)
    {
        void* raw = atomic_load_explicit(order[i], memory_order_acquire);
        if (raw)
        {
            CUresult (*fn)(char const**, void*) = NULL;
            char const* name = NULL;
            memcpy(&fn, &raw, sizeof(fn));
            if (fn(&name, obj) == 0 && name && name[0])
            {
                cbts_format_kernel_sym(name, out, cap);
                return;
            }
        }
    }
}

static void cbts_resolve_host_func(void const* func, char* out, size_t cap)
{
    out[0] = '\0';
    if (!func || !cbts_is_active_owner())
        return;
    Dl_info info;
    if (dladdr(func, &info) && info.dli_sname && info.dli_sname[0])
    {
        cbts_format_kernel_sym(info.dli_sname, out, cap);
        return;
    }
    void* gk_raw = cbts_resolve_slot(&g_real_cudaGetKernel_ptr, "__cudaGetKernel", 0);
    if (!gk_raw)
        gk_raw = cbts_resolve_slot(&g_real_cudaGetKernel_ptr, "cudaGetKernel", 0);
    if (!gk_raw)
        return;
    void* peek_raw = cbts_resolve_slot(&g_real_cudaPeekAtLastError_ptr, "cudaPeekAtLastError", 0);
    cudaError_t (*peek_fn)(void) = NULL, (*clear_fn)(void) = NULL;
    cudaError_t (*gk_fn)(void**, void const*) = NULL;
    if (peek_raw)
        memcpy(&peek_fn, &peek_raw, sizeof(peek_fn));
    cudaError_t prev_err = peek_fn ? peek_fn() : 0;
    memcpy(&gk_fn, &gk_raw, sizeof(gk_fn));
    void* kern = NULL;
    cudaError_t gk_rc = gk_fn(&kern, func);
    if (peek_fn && prev_err == 0 && peek_fn() != 0)
    {
        void* clear_raw = cbts_resolve_slot(&g_real_cudaGetLastError_ptr, "cudaGetLastError", 0);
        if (clear_raw)
        {
            memcpy(&clear_fn, &clear_raw, sizeof(clear_fn));
            (void) clear_fn();
        }
    }
    if (gk_rc == 0 && kern)
        cbts_resolve_drv_sym(kern, 1, out, cap);
}

static void cbts_resolve_drv_kern_params(void const* params, int is_v2, char* sym, size_t cap)
{
    sym[0] = '\0';
    if (!params)
        return;
    if (is_v2)
    {
        cbts_CUkernelNodeParamsV2_t const* p2 = (cbts_CUkernelNodeParamsV2_t const*) params;
        if (p2->func)
            cbts_resolve_drv_sym(p2->func, 0, sym, cap);
        if (!sym[0] && p2->kern)
            cbts_resolve_drv_sym(p2->kern, 1, sym, cap);
    }
    else if (((cbts_CUkernelNodeParamsV1_t const*) params)->func)
        cbts_resolve_drv_sym(((cbts_CUkernelNodeParamsV1_t const*) params)->func, 0, sym, cap);
}

/* --- Pending hash table, unified bag helpers, event capture, and CUgraph introspection --- */

static uint64_t cbts_hash_str(char const* s)
{
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char const* p = (unsigned char const*) s; *p; ++p)
        h = (h ^ (uint64_t) (*p)) * 1099511628211ULL;
    return h;
}

static void cbts_insert_pending_locked(char const* sym)
{
    if (!sym || !sym[0])
        return;
    if (strlen(sym) >= CBTS_MAX_SYM_LEN - 1)
        cbts_mark_overflow();
    size_t cur_cnt = atomic_load_explicit(&g_pending_count, memory_order_relaxed);
    if (cur_cnt >= (CBTS_MAX_PENDING * 3) / 4)
    {
        cbts_mark_overflow();
        return;
    }
    uint64_t mask = CBTS_MAX_PENDING - 1, idx = cbts_hash_str(sym) & mask;
    for (size_t step = 0; step < CBTS_MAX_PENDING; ++step)
    {
        if (!g_pending_used[idx])
        {
            strncpy(g_pending[idx], sym, CBTS_MAX_SYM_LEN - 1);
            g_pending[idx][CBTS_MAX_SYM_LEN - 1] = '\0';
            g_pending_used[idx] = 1;
            atomic_store_explicit(&g_pending_count, cur_cnt + 1, memory_order_release);
            return;
        }
        if (strncmp(g_pending[idx], sym, CBTS_MAX_SYM_LEN) == 0)
            return;
        idx = (idx + 1) & mask;
    }
    cbts_mark_overflow();
}

static void cbts_list_append(char list[][CBTS_MAX_SYM_LEN], size_t* count_io, char const* sym)
{
    if (!count_io || !sym || !sym[0])
        return;
    size_t cnt = *count_io;
    for (size_t i = 0; i < cnt; ++i)
        if (strncmp(list[i], sym, CBTS_MAX_SYM_LEN) == 0)
            return;
    if (cnt >= CBTS_MAX_GRAPH_KERNELS)
    {
        cbts_mark_overflow();
        return;
    }
    if (strlen(sym) >= CBTS_MAX_SYM_LEN - 1)
        cbts_mark_overflow();
    strncpy(list[cnt], sym, CBTS_MAX_SYM_LEN - 1);
    list[cnt][CBTS_MAX_SYM_LEN - 1] = '\0';
    *count_io = cnt + 1;
}

static cbts_bag_t* cbts_bag_get_locked(cbts_bag_t* arr, size_t cap, void* handle, int alloc, int loss_on_full)
{
    if (!handle)
        return NULL;
    cbts_bag_t* free_slot = NULL;
    for (size_t i = 0; i < cap; ++i)
    {
        if (arr[i].handle == handle)
            return &arr[i];
        if (!free_slot && !arr[i].handle)
            free_slot = &arr[i];
    }
    if (!alloc)
        return NULL;
    if (!free_slot)
    {
        if (loss_on_full)
            cbts_mark_loss();
        else
            cbts_mark_overflow();
        return NULL;
    }
    cbts_bag_reset(free_slot);
    free_slot->handle = free_slot->origin = handle;
    return free_slot;
}

static void cbts_bag_merge_locked(cbts_bag_t* dst, cbts_bag_t const* src)
{
    dst->has_unknown |= src->has_unknown;
    for (size_t i = 0; i < src->count; ++i)
        cbts_list_append(dst->kernels, &dst->count, src->kernels[i]);
}

static void cbts_evict_bag_handle(cbts_bag_t* arr, size_t cap, void* handle)
{
    if (!handle || !cbts_is_active_owner())
        return;
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* b = cbts_bag_get_locked(arr, cap, handle, 0, 0);
    if (b)
        cbts_bag_reset(b);
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_direct_launch(char const* sym, void* stream, int is_ptsz, uint64_t entry_epoch)
{
    if (!cbts_is_active_owner())
        return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    if (!sym || !sym[0])
    {
        cbts_mark_loss();
        if (s_bag)
            s_bag->has_unknown = 1;
    }
    else
    {
        if (entry_epoch == 0 || entry_epoch == atomic_load_explicit(&g_drain_epoch, memory_order_acquire))
            cbts_insert_pending_locked(sym);
        else
            cbts_mark_loss();
        if (s_bag)
            cbts_list_append(s_bag->kernels, &s_bag->count, sym);
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_stream_begin_capture(void* stream, int is_ptsz)
{
    if (!cbts_is_active_owner())
        return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 1, 0);
    if (bag)
    {
        cbts_bag_reset(bag);
        bag->handle = bag->origin = key;
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_event_record(void* event, void* stream, int is_ptsz)
{
    if (!event || !cbts_is_active_owner())
        return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    if (s_bag)
    {
        cbts_bag_t* e_bag = cbts_bag_get_locked(g_captured_events, CBTS_MAX_EVENTS, event, 1, 0);
        if (e_bag)
        {
            e_bag->origin = s_bag->origin;
            e_bag->has_unknown = s_bag->has_unknown;
            e_bag->count = s_bag->count;
            if (s_bag->count > 0)
                memcpy(e_bag->kernels, s_bag->kernels, s_bag->count * CBTS_MAX_SYM_LEN);
        }
    }
    else
    {
        cbts_bag_t* old_ev = cbts_bag_get_locked(g_captured_events, CBTS_MAX_EVENTS, event, 0, 0);
        if (old_ev)
            cbts_bag_reset(old_ev);
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_stream_wait_event(void* stream, void* event, int is_ptsz)
{
    if (!event || !cbts_is_active_owner())
        return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* e_bag = cbts_bag_get_locked(g_captured_events, CBTS_MAX_EVENTS, event, 0, 0);
    if (e_bag && e_bag->origin && cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, e_bag->origin, 0, 0))
    {
        cbts_bag_t* dst = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 1, 0);
        if (dst)
        {
            if (dst->origin == key && key != e_bag->origin && dst->count == 0 && !dst->has_unknown)
                dst->origin = e_bag->origin;
            cbts_bag_merge_locked(dst, e_bag);
        }
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_stream_end_capture(void* stream, void* graph, int is_ptsz)
{
    if (!cbts_is_active_owner())
        return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    if (graph)
    {
        cbts_bag_t* g_bag = cbts_bag_get_locked(g_graphs, CBTS_MAX_GRAPHS, graph, 1, 1);
        if (g_bag)
        {
            if (s_bag)
                cbts_bag_merge_locked(g_bag, s_bag);
            else
                g_bag->has_unknown = 1;
        }
    }
    void* root_key = s_bag ? s_bag->origin : key;
    for (size_t i = 0; i < CBTS_MAX_STREAMS; ++i)
        if (g_capturing_streams[i].handle
            && (g_capturing_streams[i].handle == key || g_capturing_streams[i].origin == root_key))
            cbts_bag_reset(&g_capturing_streams[i]);
    for (size_t i = 0; i < CBTS_MAX_EVENTS; ++i)
        if (g_captured_events[i].handle && g_captured_events[i].origin == root_key)
            cbts_bag_reset(&g_captured_events[i]);
    pthread_mutex_unlock(&g_mu);
}

static int cbts_introspect_graph_recursive(void* graph, cbts_bag_t* out, int depth)
{
    if (!graph || !out)
        return 0;
    if (depth > 16)
    {
        out->has_unknown = 1;
        return 1;
    }
    void* drv_gn = cbts_resolve_slot(&g_real_cuGraphGetNodes_ptr, "cuGraphGetNodes", 1);
    void* drv_nt = cbts_resolve_slot(&g_real_cuGraphNodeGetType_ptr, "cuGraphNodeGetType", 1);
    int use_drv = (drv_gn != NULL && drv_nt != NULL);
    void* gn_raw = use_drv ? drv_gn : cbts_resolve_slot(&g_real_cudaGraphGetNodes_ptr, "cudaGraphGetNodes", 0);
    void* nt_raw = use_drv ? drv_nt : cbts_resolve_slot(&g_real_cudaGraphNodeGetType_ptr, "cudaGraphNodeGetType", 0);
    if (!gn_raw || !nt_raw)
        return 0;
    CUresult (*get_nodes)(void*, void**, size_t*) = NULL;
    CUresult (*get_type)(void*, int*) = NULL;
    memcpy(&get_nodes, &gn_raw, sizeof(get_nodes));
    memcpy(&get_type, &nt_raw, sizeof(get_type));

    size_t num_nodes = 0;
    if (get_nodes(graph, NULL, &num_nodes) != 0)
        return 0;
    if (num_nodes == 0)
        return 1;
    void* stack_nodes[128];
    void** nodes = (num_nodes <= 128) ? stack_nodes : (void**) malloc(num_nodes * sizeof(void*));
    if (!nodes)
    {
        out->has_unknown = 1;
        return 1;
    }
    int ok = (get_nodes(graph, nodes, &num_nodes) == 0);
    for (size_t i = 0; ok && i < num_nodes; ++i)
    {
        int ntype = -1;
        if (get_type(nodes[i], &ntype) != 0)
            out->has_unknown = 1;
        else if (ntype == CBTS_NODE_TYPE_KERNEL)
        {
            char sym[CBTS_MAX_SYM_LEN] = {0};
            void* kp2 = use_drv
                ? cbts_resolve_slot(&g_real_cuGraphKernelNodeGetParamsV2_ptr, "cuGraphKernelNodeGetParams_v2", 1)
                : NULL;
            void* kp = use_drv
                ? (kp2 ? kp2
                       : cbts_resolve_slot(&g_real_cuGraphKernelNodeGetParamsV1_ptr, "cuGraphKernelNodeGetParams", 1))
                : cbts_resolve_slot(&g_real_cudaGraphKernelNodeGetParams_ptr, "cudaGraphKernelNodeGetParams", 0);
            if (kp)
            {
                CUresult (*fn)(void*, void*) = NULL;
                cbts_CUkernelNodeParamsV2_t p = {0};
                memcpy(&fn, &kp, sizeof(fn));
                if (fn(nodes[i], &p) == 0)
                {
                    if (use_drv)
                        cbts_resolve_drv_kern_params(&p, kp2 != NULL, sym, sizeof(sym));
                    else if (p.func)
                        cbts_resolve_host_func(p.func, sym, sizeof(sym));
                }
            }
            if (sym[0])
            {
                pthread_mutex_lock(&g_mu);
                cbts_list_append(out->kernels, &out->count, sym);
                pthread_mutex_unlock(&g_mu);
            }
            else
                out->has_unknown = 1;
        }
        else if (ntype == CBTS_NODE_TYPE_GRAPH)
        {
            void* cg_raw = use_drv
                ? cbts_resolve_slot(&g_real_cuGraphChildGraphNodeGetGraph_ptr, "cuGraphChildGraphNodeGetGraph", 1)
                : cbts_resolve_slot(&g_real_cudaGraphChildGraphNodeGetGraph_ptr, "cudaGraphChildGraphNodeGetGraph", 0);
            void* child_graph = NULL;
            if (cg_raw)
            {
                CUresult (*cg_fn)(void*, void**) = NULL;
                memcpy(&cg_fn, &cg_raw, sizeof(cg_fn));
                if (cg_fn(nodes[i], &child_graph) != 0)
                    child_graph = NULL;
            }
            if (!child_graph || !cbts_introspect_graph_recursive(child_graph, out, depth + 1))
                out->has_unknown = 1;
        }
        else if (ntype == CBTS_NODE_TYPE_HOST || ntype == CBTS_NODE_TYPE_CONDITIONAL)
            out->has_unknown = 1;
    }
    if (nodes != stack_nodes)
        free(nodes);
    return ok;
}

static void cbts_init_or_taint_bag(cbts_bag_t* table, void* handle, int reset_clean)
{
    if (!handle || !cbts_is_active_owner())
        return;
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* b = cbts_bag_get_locked(table, CBTS_MAX_GRAPHS, handle, 1, 1);
    if (b)
    {
        if (reset_clean)
        {
            b->has_unknown = 0;
            b->count = 0;
        }
        else
            b->has_unknown = 1;
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_sync_graph_from_source(
    cbts_bag_t* dst_table, void* dst_handle, void* src_graph, int try_dst_first, int replace_dst)
{
    if (!dst_handle || !cbts_is_active_owner())
        return;
    cbts_bag_t intro = {0};
    int ok = try_dst_first ? cbts_introspect_graph_recursive(dst_handle, &intro, 0) : 0;
    if (!ok && src_graph)
        ok = cbts_introspect_graph_recursive(src_graph, &intro, 0);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* dst = cbts_bag_get_locked(dst_table, CBTS_MAX_GRAPHS, dst_handle, 1, 1);
    cbts_bag_t* src = cbts_bag_get_locked(g_graphs, CBTS_MAX_GRAPHS, src_graph, 0, 0);
    if (dst)
    {
        if (replace_dst)
        {
            dst->count = 0;
            dst->has_unknown = 0;
        }
        if (ok)
            cbts_bag_merge_locked(dst, &intro);
        if (src)
            cbts_bag_merge_locked(dst, src);
        if (!ok && !src)
            dst->has_unknown = 1;
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_bag_kernel_sym(cbts_bag_t* table, void* handle, char const* sym, int taint_if_new)
{
    if (!handle || !cbts_is_active_owner())
        return;
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* b = cbts_bag_get_locked(table, CBTS_MAX_GRAPHS, handle, !taint_if_new, 1);
    if (!b && taint_if_new && (b = cbts_bag_get_locked(table, CBTS_MAX_GRAPHS, handle, 1, 1)) != NULL)
        b->has_unknown = 1;
    if (b)
    {
        if (sym && sym[0])
            cbts_list_append(b->kernels, &b->count, sym);
        else
            b->has_unknown = 1;
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_graph_launch(void* graph_exec, void* stream, int is_ptsz, uint64_t entry_epoch)
{
    if (!cbts_is_active_owner())
        return;
    void* skey = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    uint64_t cur_epoch = atomic_load_explicit(&g_drain_epoch, memory_order_acquire);
    cbts_bag_t* e_bag = cbts_bag_get_locked(g_graph_execs, CBTS_MAX_GRAPHS, graph_exec, 0, 0);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, skey, 0, 0);
    if (!e_bag)
    {
        cbts_mark_loss();
        if (s_bag)
            s_bag->has_unknown = 1;
    }
    else
    {
        if (entry_epoch != 0 && entry_epoch != cur_epoch)
            cbts_mark_loss();
        else
            for (size_t i = 0; i < e_bag->count; ++i)
                cbts_insert_pending_locked(e_bag->kernels[i]);
        if (e_bag->has_unknown)
            cbts_mark_loss();
        if (s_bag)
            cbts_bag_merge_locked(s_bag, e_bag);
    }
    pthread_mutex_unlock(&g_mu);
}

/* --- Exported control / drain / simulation API consumed by Python `NativePortalTracker` --- */

#define CBTS_EXPORT_FN(RET, SYM, PARAMS, BODY)                                                                         \
    __attribute__((visibility("default"))) RET SYM PARAMS                                                              \
    {                                                                                                                  \
        BODY;                                                                                                          \
    }

CBTS_EXPORT_FN(int, cbts_cuda_probe_ready, (void), return cbts_is_active_owner() ? 1 : 0)
CBTS_EXPORT_FN(int, cbts_cuda_has_dlsym_interposer, (void), return 1)
CBTS_EXPORT_FN(int, cbts_cuda_consume_overflow, (void),
    return cbts_is_active_owner() ? atomic_exchange_explicit(&g_overflow_taint, 0, memory_order_acq_rel) : 0)
CBTS_EXPORT_FN(int, cbts_cuda_consume_loss, (void),
    return cbts_is_active_owner() ? atomic_exchange_explicit(&g_loss_taint, 0, memory_order_acq_rel) : 0)

__attribute__((visibility("default"))) void cbts_cuda_disable_in_process(void)
{
    pid_t cur = getpid(), owner = atomic_load_explicit(&g_owner_pid, memory_order_acquire);
    atomic_store_explicit(&g_disabled, 1, memory_order_release);
    atomic_store_explicit(&g_pending_count, 0, memory_order_release);
    atomic_store_explicit(&g_overflow_taint, 0, memory_order_release);
    atomic_store_explicit(&g_loss_taint, 0, memory_order_release);
    if (owner == cur && pthread_mutex_trylock(&g_mu) == 0)
    {
        memset(g_pending_used, 0, sizeof(g_pending_used));
        pthread_mutex_unlock(&g_mu);
    }
}

__attribute__((visibility("default"))) size_t cbts_cuda_drain_kernels(char* out_buf, size_t buf_cap)
{
    if (out_buf && buf_cap > 0)
        out_buf[0] = '\0';
    if (!cbts_is_active_owner())
        return 0;
    atomic_store_explicit(&g_drained_by_python, 1, memory_order_release);
    if (!out_buf || buf_cap < 2)
        return 0;
    size_t written = 0;
    pthread_mutex_lock(&g_mu);
    atomic_fetch_add_explicit(&g_drain_epoch, 1, memory_order_acq_rel);
    for (size_t i = 0; i < CBTS_MAX_PENDING; ++i)
    {
        if (!g_pending_used[i])
            continue;
        size_t len = strlen(g_pending[i]);
        if (written + len + 1 >= buf_cap)
        {
            if (written > 0)
                break;
            cbts_mark_overflow();
        }
        else
        {
            memcpy(out_buf + written, g_pending[i], len);
            out_buf[written + len] = '\n';
            written += len + 1;
        }
        g_pending_used[i] = 0;
        size_t cnt = atomic_load_explicit(&g_pending_count, memory_order_relaxed);
        if (cnt > 0)
            atomic_store_explicit(&g_pending_count, cnt - 1, memory_order_release);
        if (written == 0)
            break;
    }
    out_buf[written] = '\0';
    pthread_mutex_unlock(&g_mu);
    return written;
}

static void cbts_sim_fmt_and_rec(char const* kname, void* h, int is_graph)
{
    if ((!h && is_graph) || !cbts_is_active_owner())
        return;
    char buf[CBTS_MAX_SYM_LEN] = {0};
    cbts_format_kernel_sym(kname, buf, sizeof(buf));
    if (is_graph)
        cbts_record_bag_kernel_sym(g_graphs, h, buf, 0);
    else
        cbts_record_direct_launch(buf, h, 0, 0);
}

CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_add_kernel_node, (void* g, char const* k), cbts_sim_fmt_and_rec(k, g, 1))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_launch, (char const* k, void* s), cbts_sim_fmt_and_rec(k, s, 0))

CBTS_EXPORT_FN(void, cbts_cuda_simulate_stream_begin_capture, (void* s), cbts_record_stream_begin_capture(s, 0))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_stream_end_capture, (void* s, void* g), cbts_record_stream_end_capture(s, g, 0))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_instantiate, (void* ge, void* g),
    cbts_sync_graph_from_source(g_graph_execs, ge, g, 0, 1))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_exec_update, (void* ge, void* g),
    cbts_sync_graph_from_source(g_graph_execs, ge, g, 0, 1))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_launch, (void* ge), cbts_record_graph_launch(ge, NULL, 0, 0))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_destroy, (void* g), cbts_evict_bag_handle(g_graphs, CBTS_MAX_GRAPHS, g))
CBTS_EXPORT_FN(
    void, cbts_cuda_simulate_graph_exec_destroy, (void* ge), cbts_evict_bag_handle(g_graph_execs, CBTS_MAX_GRAPHS, ge))
/* --- Shared execution helpers for CUDA Runtime, Driver, and dynamic pool interceptors --- */

#define CBTS_DEF_EXEC(NAME, SIG_ARGS, PARAMS, CALL_ARGS, POST_STMT)                                                    \
    static int NAME PARAMS                                                                                             \
    {                                                                                                                  \
        int(*fn) SIG_ARGS = NULL;                                                                                      \
        if (!raw_fn)                                                                                                   \
            return CBTS_MISS_ERR(is_drv);                                                                              \
        memcpy(&fn, &raw_fn, sizeof(fn));                                                                              \
        uint64_t ep = atomic_load_explicit(&g_drain_epoch, memory_order_acquire);                                      \
        (void) ep;                                                                                                     \
        int rc = fn CALL_ARGS;                                                                                         \
        if (rc == 0)                                                                                                   \
        {                                                                                                              \
            POST_STMT;                                                                                                 \
        }                                                                                                              \
        return rc;                                                                                                     \
    }

static void cbts_post_launch(int is_drv, int is_kern_obj, void const* target, void* s, int is_ptsz, uint64_t ep)
{
    if (!cbts_is_active_owner())
        return;
    char sym[CBTS_MAX_SYM_LEN];
    if (is_drv || is_kern_obj)
        cbts_resolve_drv_sym((void*) target, is_kern_obj, sym, sizeof(sym));
    else
        cbts_resolve_host_func(target, sym, sizeof(sym));
    cbts_record_direct_launch(sym, s, is_ptsz, ep);
}

static void cbts_post_node_op(int is_exec, int is_drv, int mode, void* h, void const* p)
{
    if (!h || !cbts_is_active_owner())
        return;
    cbts_bag_t* tbl = is_exec ? g_graph_execs : g_graphs;
    if (mode == 0)
        cbts_sync_graph_from_source(g_graphs, h, (void*) p, 0, 0);
    else if (mode == 1)
        cbts_init_or_taint_bag(g_graphs, h, 0);
    else if (mode <= 4)
    {
        char sym[CBTS_MAX_SYM_LEN] = {0};
        if (is_drv)
            cbts_resolve_drv_kern_params(p, mode == 4, sym, sizeof(sym));
        else if (p && ((cbts_cudaKernelNodeParams_t const*) p)->func)
            cbts_resolve_host_func(((cbts_cudaKernelNodeParams_t const*) p)->func, sym, sizeof(sym));
        cbts_record_bag_kernel_sym(tbl, h, sym, is_exec);
    }
    else
    {
        cbts_genericNodeParams_t const* gp = (cbts_genericNodeParams_t const*) p;
        if (!gp || gp->type == CBTS_NODE_TYPE_HOST || gp->type == CBTS_NODE_TYPE_CONDITIONAL
            || (is_exec && gp->type == CBTS_NODE_TYPE_GRAPH))
            cbts_init_or_taint_bag(tbl, h, 0);
        else if (gp->type == CBTS_NODE_TYPE_KERNEL)
        {
            char sym[CBTS_MAX_SYM_LEN] = {0};
            if (is_drv)
                cbts_resolve_drv_kern_params(&gp->u.kern, 1, sym, sizeof(sym));
            else if (gp->u.kern.func)
                cbts_resolve_host_func(gp->u.kern.func, sym, sizeof(sym));
            if (!sym[0] && gp->u.kern.kern)
                cbts_resolve_drv_sym(gp->u.kern.kern, 1, sym, sizeof(sym));
            cbts_record_bag_kernel_sym(tbl, h, sym, is_exec);
        }
        else if (gp->type == CBTS_NODE_TYPE_GRAPH)
            cbts_sync_graph_from_source(g_graphs, h, gp->u.child_graph, 0, 0);
    }
}

CBTS_DEF_EXEC(cbts_exec_rt_launch, (void const*, cbts_dim3_t, cbts_dim3_t, void**, size_t, cudaStream_t),
    (void* raw_fn, int is_drv, int is_kern_obj, int is_ptsz, void const* t, cbts_dim3_t gd, cbts_dim3_t bd, void** a,
        size_t sm, cudaStream_t s),
    (t, gd, bd, a, sm, s), cbts_post_launch(0, is_kern_obj, t, s, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_rt_launch_ex, (cbts_cudaLaunchConfig_t const*, void const*, void**),
    (void* raw_fn, int is_drv, int is_ptsz, cbts_cudaLaunchConfig_t const* cfg, void const* f, void** a), (cfg, f, a),
    cbts_post_launch(0, 0, f, cfg ? cfg->stream : NULL, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_cuLaunchKernel,
    (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**),
    (void* raw_fn, int is_drv, int is_ptsz, CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1,
        unsigned b2, unsigned b3, unsigned sm, CUstream s, void** p, void** x),
    (f, g1, g2, g3, b1, b2, b3, sm, s, p, x), cbts_post_launch(1, 0, f, s, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_cuLaunchKernelEx, (cbts_CUlaunchConfig_t const*, CUfunction, void**, void**),
    (void* raw_fn, int is_drv, int is_ptsz, cbts_CUlaunchConfig_t const* cfg, CUfunction f, void** p, void** x),
    (cfg, f, p, x), cbts_post_launch(1, 0, f, cfg ? cfg->hStream : NULL, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_cuLaunchCoop,
    (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**),
    (void* raw_fn, int is_drv, int is_ptsz, CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1,
        unsigned b2, unsigned b3, unsigned sm, CUstream s, void** p),
    (f, g1, g2, g3, b1, b2, b3, sm, s, p), cbts_post_launch(1, 0, f, s, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_begin_capture, (void*, int), (void* raw_fn, int is_drv, int is_ptsz, void* s, int m), (s, m),
    cbts_record_stream_begin_capture(s, is_ptsz))
CBTS_DEF_EXEC(cbts_exec_end_capture, (void*, void**), (void* raw_fn, int is_drv, int is_ptsz, void* s, void** g),
    (s, g), if (g) cbts_record_stream_end_capture(s, *g, is_ptsz))
CBTS_DEF_EXEC(cbts_exec_ptr2, (void*, void*), (void* raw_fn, int is_drv, int is_launch, int is_ptsz, void* a, void* b),
    (a, b), (is_launch ? cbts_record_graph_launch(a, b, is_ptsz, ep) : cbts_record_event_record(a, b, is_ptsz)))
CBTS_DEF_EXEC(cbts_exec_ev3, (void*, void*, unsigned),
    (void* raw_fn, int is_drv, int is_wait, int is_ptsz, void* a, void* b, unsigned fl), (a, b, fl),
    (is_wait ? cbts_record_stream_wait_event(a, b, is_ptsz) : cbts_record_event_record(a, b, is_ptsz)))
CBTS_DEF_EXEC(cbts_exec_ptr1, (void*), (void* raw_fn, int is_drv, int kind, void* h), (h),
    (kind < 0 ? cbts_record_stream_begin_capture(h, kind == -2)
              : cbts_evict_bag_handle(kind == 0 ? g_captured_events : (kind == 1 ? g_graphs : g_graph_execs),
                  kind == 0 ? CBTS_MAX_EVENTS : CBTS_MAX_GRAPHS, h)))
CBTS_DEF_EXEC(cbts_exec_graph_create, (void**, unsigned), (void* raw_fn, int is_drv, void** g, unsigned fl), (g, fl),
    if (g && *g) cbts_init_or_taint_bag(g_graphs, *g, 1))
CBTS_DEF_EXEC(cbts_exec_graph_clone, (void**, void*), (void* raw_fn, int is_drv, void** c, void* o), (c, o),
    if (c && *c) cbts_sync_graph_from_source(g_graphs, *c, o, 1, 1))
CBTS_DEF_EXEC(cbts_exec_add_node5, (void**, void*, void const*, size_t, void const*),
    (void* raw_fn, int is_drv, int mode, void** n, void* g, void const* d, size_t nd, void const* p), (n, g, d, nd, p),
    cbts_post_node_op(0, is_drv, mode, g, p))
CBTS_DEF_EXEC(cbts_exec_graph_inst_v1, (void**, void*, void*, char*, size_t),
    (void* raw_fn, int is_drv, void** e, void* g, void* en, char* lb, size_t bs), (e, g, en, lb, bs),
    if (e && *e) cbts_sync_graph_from_source(g_graph_execs, *e, g, 0, 1))
CBTS_DEF_EXEC(cbts_exec_graph_inst_flags, (void**, void*, unsigned long long),
    (void* raw_fn, int is_drv, void** e, void* g, unsigned long long fl), (e, g, fl),
    if (e && *e) cbts_sync_graph_from_source(g_graph_execs, *e, g, 0, 1))
CBTS_DEF_EXEC(cbts_exec_graph_inst_params, (void**, void*, void*),
    (void* raw_fn, int is_drv, void** e, void* g, void* p), (e, g, p),
    if (e && *e) cbts_sync_graph_from_source(g_graph_execs, *e, g, 0, 1))
CBTS_DEF_EXEC(cbts_exec_graph_update_v1, (void*, void*, void*, void*),
    (void* raw_fn, int is_drv, void* e, void* g, void* en, void* ur), (e, g, en, ur),
    if (e && (!ur || *(int const*) ur == 0)) cbts_sync_graph_from_source(g_graph_execs, e, g, 0, 1))
CBTS_DEF_EXEC(
    cbts_exec_set_node3, (void*, void*, void const*),
    (void* raw_fn, int is_drv, int mode, void* e, void* n, void const* p), (e, n, p), if (mode < 0) {
        if (e && (!p || ((cbts_graphExecUpdateResultInfo_t const*) p)->result == 0))
            cbts_sync_graph_from_source(g_graph_execs, e, n, 0, 1);
    } else cbts_post_node_op(1, is_drv, mode, e, p))

/* --- Direct exported hooks & multi-slot dynamic pools (`cuGetProcAddress*` / `dlsym`) --- */

typedef struct
{
    _Atomic(void*) targets[4];
    void* wrappers[4];
} cbts_dyn_pool_t;

static void* cbts_bind_dyn_pool(cbts_dyn_pool_t* pool, void* real_target)
{
    if (!pool || !real_target || cbts_is_self_addr(real_target))
        return real_target;
    for (size_t i = 0; i < 4; ++i)
    {
        void* cur = atomic_load_explicit(&pool->targets[i], memory_order_acquire);
        if (cur == real_target)
            return pool->wrappers[i];
        if (!cur)
        {
            void* expected = NULL;
            if (atomic_compare_exchange_strong(&pool->targets[i], &expected, real_target) || expected == real_target)
                return pool->wrappers[i];
        }
    }
    cbts_mark_loss();
    return real_target;
}

#define CBTS_EXPORT_HOOK_EX(RET, SYM, FB_SYM, IS_DRV, PTSZ, PARAMS, CALL_EXPR)                                         \
    __attribute__((visibility("default"))) RET SYM PARAMS                                                              \
    {                                                                                                                  \
        static _Atomic(void*) s_slot = NULL;                                                                           \
        char const* fb = (FB_SYM);                                                                                     \
        void* raw = cbts_resolve_slot(&s_slot, #SYM, (IS_DRV));                                                        \
        if (!raw && fb)                                                                                                \
            raw = cbts_resolve_slot(&s_slot, fb, (IS_DRV));                                                            \
        int const is_drv = (IS_DRV), ptsz = (PTSZ);                                                                    \
        (void) is_drv, (void) ptsz;                                                                                    \
        return CALL_EXPR;                                                                                              \
    }

#define CBTS_EXPORT_HOOK(RET, SYM, IS_DRV, PARAMS, CALL_EXPR)                                                          \
    CBTS_EXPORT_HOOK_EX(RET, SYM, NULL, IS_DRV, 0, PARAMS, CALL_EXPR)
#define CBTS_EXPORT_HOOK_PTSZ(RET, SYM, IS_DRV, PARAMS, CALL_EXPR)                                                     \
    CBTS_EXPORT_HOOK_EX(RET, SYM, NULL, IS_DRV, 0, PARAMS, CALL_EXPR)                                                  \
    CBTS_EXPORT_HOOK_EX(RET, SYM##_ptsz, NULL, IS_DRV, 1, PARAMS, CALL_EXPR)
#define CBTS_EXPORT_HOOK_FB(RET, SYM, FB_SYM, IS_DRV, PARAMS, CALL_EXPR)                                               \
    CBTS_EXPORT_HOOK_EX(RET, SYM, FB_SYM, IS_DRV, 0, PARAMS, CALL_EXPR)

#define CBTS_DECL_POOL_SLOT(NAME, IDX, PTSZ, RET, ARGS, CALL_EXPR)                                                     \
    static RET cbts_dyn_##NAME##_##IDX ARGS                                                                            \
    {                                                                                                                  \
        void* raw = atomic_load_explicit(&g_pool_##NAME.targets[IDX], memory_order_acquire);                           \
        int const is_drv = 1, ptsz = (PTSZ);                                                                           \
        (void) is_drv, (void) ptsz;                                                                                    \
        return CALL_EXPR;                                                                                              \
    }

#define CBTS_DECL_POOL4_EX(NAME, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    static cbts_dyn_pool_t g_pool_##NAME;                                                                              \
    CBTS_DECL_POOL_SLOT(NAME, 0, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    CBTS_DECL_POOL_SLOT(NAME, 1, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    CBTS_DECL_POOL_SLOT(NAME, 2, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    CBTS_DECL_POOL_SLOT(NAME, 3, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    static cbts_dyn_pool_t g_pool_##NAME = {{NULL, NULL, NULL, NULL},                                                  \
        {(void*) &cbts_dyn_##NAME##_0, (void*) &cbts_dyn_##NAME##_1, (void*) &cbts_dyn_##NAME##_2,                     \
            (void*) &cbts_dyn_##NAME##_3}}

#define CBTS_DECL_POOL4(NAME, RET, ARGS, CALL_EXPR) CBTS_DECL_POOL4_EX(NAME, 0, RET, ARGS, CALL_EXPR)

#define CBTS_DRV_HOOK_POOL(POOL_NAME, SYM, PARAMS, CALL_EXPR)                                                          \
    CBTS_EXPORT_HOOK(CUresult, SYM, 1, PARAMS, CALL_EXPR)                                                              \
    CBTS_DECL_POOL4(POOL_NAME, CUresult, PARAMS, CALL_EXPR)

#define CBTS_DRV_HOOK_POOL_PTSZ(POOL_BASE, SYM, PARAMS, CALL_EXPR)                                                     \
    CBTS_EXPORT_HOOK_PTSZ(CUresult, SYM, 1, PARAMS, CALL_EXPR)                                                         \
    CBTS_DECL_POOL4_EX(POOL_BASE##_leg, 0, CUresult, PARAMS, CALL_EXPR);                                               \
    CBTS_DECL_POOL4_EX(POOL_BASE##_ptsz, 1, CUresult, PARAMS, CALL_EXPR)

#define CBTS_RT_DRV_POOL(POOL_NAME, RT_SYM, DRV_SYM, PARAMS, CALL_EXPR)                                                \
    CBTS_EXPORT_HOOK(cudaError_t, RT_SYM, 0, PARAMS, CALL_EXPR)                                                        \
    CBTS_DRV_HOOK_POOL(POOL_NAME, DRV_SYM, PARAMS, CALL_EXPR)

#define CBTS_RT_DRV_POOL_PTSZ(POOL_BASE, RT_SYM, DRV_SYM, PARAMS, CALL_EXPR)                                           \
    CBTS_EXPORT_HOOK_PTSZ(cudaError_t, RT_SYM, 0, PARAMS, CALL_EXPR)                                                   \
    CBTS_DRV_HOOK_POOL_PTSZ(POOL_BASE, DRV_SYM, PARAMS, CALL_EXPR)

/* Runtime-only & asymmetric exported hooks */
#define CBTS_RT_LAUNCH_PTSZ(SYM, FT, KO)                                                                               \
    CBTS_EXPORT_HOOK_PTSZ(cudaError_t, SYM, 0, (FT f, cbts_dim3_t gd, cbts_dim3_t bd, void** a, size_t sm, void* s),   \
        cbts_exec_rt_launch(raw, 0, KO, ptsz, f, gd, bd, a, sm, s))
CBTS_RT_LAUNCH_PTSZ(cudaLaunchKernel, void const*, 0)
CBTS_RT_LAUNCH_PTSZ(__cudaLaunchKernel, void*, 1)
CBTS_RT_LAUNCH_PTSZ(cudaLaunchCooperativeKernel, void const*, 0)
CBTS_EXPORT_HOOK_PTSZ(cudaError_t, cudaLaunchKernelExC, 0,
    (cbts_cudaLaunchConfig_t const* cfg, void const* f, void** a), cbts_exec_rt_launch_ex(raw, 0, ptsz, cfg, f, a))
CBTS_EXPORT_HOOK_PTSZ(
    cudaError_t, cudaStreamBeginCapture, 0, (cudaStream_t s, int m), cbts_exec_begin_capture(raw, 0, ptsz, s, m))
CBTS_EXPORT_HOOK(cudaError_t, cudaEventDestroy, 0, (cudaEvent_t e), cbts_exec_ptr1(raw, 0, 0, e))
CBTS_EXPORT_HOOK_FB(CUresult, cuEventDestroy_v2, "cuEventDestroy", 1, (CUevent e), cbts_exec_ptr1(raw, 1, 0, e))
CBTS_EXPORT_HOOK(CUresult, cuEventDestroy, 1, (CUevent e), cbts_exec_ptr1(raw, 1, 0, e))
CBTS_EXPORT_HOOK(cudaError_t, cudaGraphAddKernelNode, 0,
    (void** n, cudaGraph_t g, void const* d, size_t nd, cbts_cudaKernelNodeParams_t const* p),
    cbts_exec_add_node5(raw, 0, 2, n, g, d, nd, p))
CBTS_EXPORT_HOOK(cudaError_t, cudaGraphExecKernelNodeSetParams, 0,
    (cudaGraphExec_t e, void* n, cbts_cudaKernelNodeParams_t const* p), cbts_exec_set_node3(raw, 0, 0, e, n, p))

/* Paired Runtime + Driver + Dynamic-pool hooks */
CBTS_RT_DRV_POOL_PTSZ(cuEndCap, cudaStreamEndCapture, cuStreamEndCapture, (void* s, void** g),
    cbts_exec_end_capture(raw, is_drv, ptsz, s, g));
CBTS_RT_DRV_POOL_PTSZ(
    cuEventRec, cudaEventRecord, cuEventRecord, (void* e, void* s), cbts_exec_ptr2(raw, is_drv, 0, ptsz, e, s));
CBTS_RT_DRV_POOL_PTSZ(cuEventRecFlags, cudaEventRecordWithFlags, cuEventRecordWithFlags,
    (void* e, void* s, unsigned fl), cbts_exec_ev3(raw, is_drv, 0, ptsz, e, s, fl));
CBTS_RT_DRV_POOL_PTSZ(cuWaitEvent, cudaStreamWaitEvent, cuStreamWaitEvent, (void* s, void* e, unsigned fl),
    cbts_exec_ev3(raw, is_drv, 1, ptsz, s, e, fl));
CBTS_RT_DRV_POOL(cuGraphCreate_dyn, cudaGraphCreate, cuGraphCreate, (void** g, unsigned fl),
    cbts_exec_graph_create(raw, is_drv, g, fl));
CBTS_RT_DRV_POOL(
    cuGraphClone_dyn, cudaGraphClone, cuGraphClone, (void** c, void* o), cbts_exec_graph_clone(raw, is_drv, c, o));
CBTS_RT_DRV_POOL(cuAddChildNode_dyn, cudaGraphAddChildGraphNode, cuGraphAddChildGraphNode,
    (void** n, void* g, void const* d, size_t nd, void* c), cbts_exec_add_node5(raw, is_drv, 0, n, g, d, nd, c));
CBTS_RT_DRV_POOL(cuAddHostNode_dyn, cudaGraphAddHostNode, cuGraphAddHostNode,
    (void** n, void* g, void const* d, size_t nd, void const* p), cbts_exec_add_node5(raw, is_drv, 1, n, g, d, nd, p));
CBTS_RT_DRV_POOL(cuAddGenNode, cudaGraphAddNode, cuGraphAddNode,
    (void** n, void* g, void const* d, size_t nd, void const* p), cbts_exec_add_node5(raw, is_drv, 5, n, g, d, nd, p));
CBTS_RT_DRV_POOL(cuGraphInst_v1, cudaGraphInstantiate, cuGraphInstantiate,
    (void** e, void* g, void* en, char* lb, size_t bs), cbts_exec_graph_inst_v1(raw, is_drv, e, g, en, lb, bs));
CBTS_RT_DRV_POOL(cuGraphInst_flags, cudaGraphInstantiateWithFlags, cuGraphInstantiateWithFlags,
    (void** e, void* g, unsigned long long fl), cbts_exec_graph_inst_flags(raw, is_drv, e, g, fl));
CBTS_EXPORT_HOOK_PTSZ(cudaError_t, cudaGraphInstantiateWithParams, 0, (void** e, void* g, void* p),
    cbts_exec_graph_inst_params(raw, 0, e, g, p))
CBTS_EXPORT_HOOK_PTSZ(CUresult, cuGraphInstantiateWithParams, 1, (void** e, void* g, void* p),
    cbts_exec_graph_inst_params(raw, 1, e, g, p))
CBTS_DECL_POOL4(
    cuGraphInst_params, CUresult, (void** e, void* g, void* p), cbts_exec_graph_inst_params(raw, 1, e, g, p));
CBTS_RT_DRV_POOL(cuGraphUpdate_v1, cudaGraphExecUpdate, cuGraphExecUpdate, (void* e, void* g, void* en, void* ur),
    cbts_exec_graph_update_v1(raw, is_drv, e, g, en, ur));
CBTS_RT_DRV_POOL(cuGraphUpdate_v2, cudaGraphExecUpdate_v2, cuGraphExecUpdate_v2, (void* e, void* g, void* ri),
    cbts_exec_set_node3(raw, is_drv, -1, e, g, ri));
CBTS_RT_DRV_POOL(cuExecSetNode, cudaGraphExecNodeSetParams, cuGraphExecNodeSetParams, (void* e, void* n, void const* p),
    cbts_exec_set_node3(raw, is_drv, 5, e, n, p));
CBTS_RT_DRV_POOL_PTSZ(
    cuGraphLaunch, cudaGraphLaunch, cuGraphLaunch, (void* e, void* s), cbts_exec_ptr2(raw, is_drv, 1, ptsz, e, s));
CBTS_RT_DRV_POOL(cuGraphDestroy_dyn, cudaGraphDestroy, cuGraphDestroy, (void* g), cbts_exec_ptr1(raw, is_drv, 1, g));
CBTS_RT_DRV_POOL(
    cuGraphExecDestroy_dyn, cudaGraphExecDestroy, cuGraphExecDestroy, (void* e), cbts_exec_ptr1(raw, is_drv, 2, e));

/* Driver-specific exported hooks & dynamic pools */
CBTS_DRV_HOOK_POOL_PTSZ(cuLaunchKernel, cuLaunchKernel,
    (CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1, unsigned b2, unsigned b3, unsigned sm,
        CUstream s, void** p, void** x),
    cbts_exec_cuLaunchKernel(raw, 1, ptsz, f, g1, g2, g3, b1, b2, b3, sm, s, p, x));
CBTS_DRV_HOOK_POOL_PTSZ(cuLaunchKernelEx, cuLaunchKernelEx,
    (cbts_CUlaunchConfig_t const* cfg, CUfunction f, void** p, void** x),
    cbts_exec_cuLaunchKernelEx(raw, 1, ptsz, cfg, f, p, x));
CBTS_DRV_HOOK_POOL_PTSZ(cuLaunchCoop, cuLaunchCooperativeKernel,
    (CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1, unsigned b2, unsigned b3, unsigned sm,
        CUstream s, void** p),
    cbts_exec_cuLaunchCoop(raw, 1, ptsz, f, g1, g2, g3, b1, b2, b3, sm, s, p));
CBTS_EXPORT_HOOK_PTSZ(
    CUresult, cuStreamBeginCapture, 1, (CUstream s, int m), cbts_exec_begin_capture(raw, 1, ptsz, s, m))
CBTS_EXPORT_HOOK_FB(CUresult, cuStreamBeginCapture_v2, "cuStreamBeginCapture", 1, (CUstream s, int m),
    cbts_exec_begin_capture(raw, 1, 0, s, m))
CBTS_EXPORT_HOOK_FB(CUresult, cuStreamBeginCapture_v2_ptsz, "cuStreamBeginCapture_ptsz", 1, (CUstream s, int m),
    cbts_exec_begin_capture(raw, 1, 1, s, m))
CBTS_DECL_POOL4_EX(cuBeginCap_v1_leg, 0, CUresult, (CUstream s), cbts_exec_ptr1(raw, 1, -1, s));
CBTS_DECL_POOL4_EX(cuBeginCap_v1_ptsz, 1, CUresult, (CUstream s), cbts_exec_ptr1(raw, 1, -2, s));
CBTS_DECL_POOL4_EX(cuBeginCap_v2_leg, 0, CUresult, (CUstream s, int m), cbts_exec_begin_capture(raw, 1, ptsz, s, m));
CBTS_DECL_POOL4_EX(cuBeginCap_v2_ptsz, 1, CUresult, (CUstream s, int m), cbts_exec_begin_capture(raw, 1, ptsz, s, m));
CBTS_DRV_HOOK_POOL(cuAddKernNode_v1, cuGraphAddKernelNode,
    (void** n, CUgraph g, void const* d, size_t nd, void const* p), cbts_exec_add_node5(raw, 1, 3, n, g, d, nd, p));
CBTS_DRV_HOOK_POOL(cuAddKernNode_v2, cuGraphAddKernelNode_v2,
    (void** n, CUgraph g, void const* d, size_t nd, void const* p), cbts_exec_add_node5(raw, 1, 4, n, g, d, nd, p));
CBTS_EXPORT_HOOK(CUresult, cuGraphInstantiate_v2, 1, (CUgraphExec * e, CUgraph g, void* en, char* lb, size_t bs),
    cbts_exec_graph_inst_v1(raw, 1, e, g, en, lb, bs))
CBTS_DRV_HOOK_POOL(cuExecSetKern_v1, cuGraphExecKernelNodeSetParams, (CUgraphExec e, void* n, void const* p),
    cbts_exec_set_node3(raw, 1, 3, e, n, p));
CBTS_DRV_HOOK_POOL(cuExecSetKern_v2, cuGraphExecKernelNodeSetParams_v2, (CUgraphExec e, void* n, void const* p),
    cbts_exec_set_node3(raw, 1, 4, e, n, p));

typedef struct
{
    char const* name;
    int min_ver_for_v2;
    cbts_dyn_pool_t *pool_default, *pool_alt;
} cbts_drv_interpose_t;

#define CBTS_IPT(S, P)                                                                                                 \
    {#S "_ptsz", 0, &g_pool_##P##_ptsz, NULL},                                                                         \
    {                                                                                                                  \
        #S, 0, &g_pool_##P##_leg, &g_pool_##P##_ptsz                                                                   \
    }

static void* cbts_interpose_driver_target(
    char const* symbol, void* real_ptr, int cudaVersion, uint64_t flags, int from_gpa)
{
    if (!symbol || !real_ptr || cbts_is_self_addr(real_ptr))
        return real_ptr;
    int is_ptsz = ((flags & CBTS_GPA_FLAG_PTDS) != 0 && (flags & CBTS_GPA_FLAG_LEGACY_STREAM) == 0) ? 1 : 0;
    if (strcmp(symbol, "cuGraphKernelNodeGetParams") == 0)
    {
        cbts_store_if_null((from_gpa && cudaVersion >= 12000) ? &g_real_cuGraphKernelNodeGetParamsV2_ptr
                                                              : &g_real_cuGraphKernelNodeGetParamsV1_ptr,
            real_ptr);
        return real_ptr;
    }
    for (size_t i = 0; i < sizeof(g_drv_helpers) / sizeof(g_drv_helpers[0]); ++i)
        if (strcmp(symbol, g_drv_helpers[i].dlsym_name) == 0)
        {
            cbts_store_if_null(g_drv_helpers[i].slot, real_ptr);
            return real_ptr;
        }
    if (strcmp(symbol, "cuStreamBeginCapture_ptsz") == 0 || strcmp(symbol, "cuStreamBeginCapture") == 0)
    {
        int p = (strcmp(symbol, "cuStreamBeginCapture_ptsz") == 0) ? 1 : is_ptsz;
        int v1 = (from_gpa && cudaVersion > 0 && cudaVersion < 10010) ? 1 : 0;
        return cbts_bind_dyn_pool(v1 ? (p ? &g_pool_cuBeginCap_v1_ptsz : &g_pool_cuBeginCap_v1_leg)
                                     : (p ? &g_pool_cuBeginCap_v2_ptsz : &g_pool_cuBeginCap_v2_leg),
            real_ptr);
    }
    static cbts_drv_interpose_t const s_table[] = {
        CBTS_IPT(cuLaunchKernel, cuLaunchKernel),
        CBTS_IPT(cuLaunchKernelEx, cuLaunchKernelEx),
        CBTS_IPT(cuLaunchCooperativeKernel, cuLaunchCoop),
        CBTS_IPT(cuStreamBeginCapture_v2, cuBeginCap_v2),
        CBTS_IPT(cuStreamEndCapture, cuEndCap),
        CBTS_IPT(cuEventRecord, cuEventRec),
        CBTS_IPT(cuEventRecordWithFlags, cuEventRecFlags),
        CBTS_IPT(cuStreamWaitEvent, cuWaitEvent),
        CBTS_IPT(cuGraphLaunch, cuGraphLaunch),
        {"cuGraphCreate", 0, &g_pool_cuGraphCreate_dyn, NULL},
        {"cuGraphClone", 0, &g_pool_cuGraphClone_dyn, NULL},
        {"cuGraphAddChildGraphNode", 0, &g_pool_cuAddChildNode_dyn, NULL},
        {"cuGraphAddHostNode", 0, &g_pool_cuAddHostNode_dyn, NULL},
        {"cuGraphAddNode", 0, &g_pool_cuAddGenNode, NULL},
        {"cuGraphAddNode_v2", 0, &g_pool_cuAddGenNode, NULL},
        {"cuGraphAddKernelNode_v2", 0, &g_pool_cuAddKernNode_v2, NULL},
        {"cuGraphAddKernelNode", 12000, &g_pool_cuAddKernNode_v1, &g_pool_cuAddKernNode_v2},
        {"cuGraphInstantiateWithFlags", 0, &g_pool_cuGraphInst_flags, NULL},
        {"cuGraphInstantiateWithParams", 0, &g_pool_cuGraphInst_params, NULL},
        {"cuGraphInstantiateWithParams_ptsz", 0, &g_pool_cuGraphInst_params, NULL},
        {"cuGraphInstantiate_v2", 0, &g_pool_cuGraphInst_v1, NULL},
        {"cuGraphInstantiate", 12000, &g_pool_cuGraphInst_v1, &g_pool_cuGraphInst_flags},
        {"cuGraphExecUpdate_v2", 0, &g_pool_cuGraphUpdate_v2, NULL},
        {"cuGraphExecUpdate", 12000, &g_pool_cuGraphUpdate_v1, &g_pool_cuGraphUpdate_v2},
        {"cuGraphExecKernelNodeSetParams_v2", 0, &g_pool_cuExecSetKern_v2, NULL},
        {"cuGraphExecKernelNodeSetParams", 12000, &g_pool_cuExecSetKern_v1, &g_pool_cuExecSetKern_v2},
        {"cuGraphExecNodeSetParams", 0, &g_pool_cuExecSetNode, NULL},
        {"cuGraphDestroy", 0, &g_pool_cuGraphDestroy_dyn, NULL},
        {"cuGraphExecDestroy", 0, &g_pool_cuGraphExecDestroy_dyn, NULL},
    };
    for (size_t i = 0; i < sizeof(s_table) / sizeof(s_table[0]); ++i)
        if (strcmp(symbol, s_table[i].name) == 0)
        {
            int alt = s_table[i].min_ver_for_v2 > 0 ? (from_gpa && cudaVersion >= s_table[i].min_ver_for_v2)
                                                    : (s_table[i].pool_alt != NULL && is_ptsz);
            return cbts_bind_dyn_pool(alt ? s_table[i].pool_alt : s_table[i].pool_default, real_ptr);
        }
    return real_ptr;
}

typedef CUresult (*cbts_gpa_v1_fn)(char const*, void**, int, uint64_t);
typedef CUresult (*cbts_gpa_v2_fn)(char const*, void**, int, uint64_t, void*);

static void cbts_gpa_prefetch_helpers(cbts_gpa_v1_fn fn1, cbts_gpa_v2_fn fn2, int ver)
{
    for (size_t i = 0; i < sizeof(g_drv_helpers) / sizeof(g_drv_helpers[0]); ++i)
    {
        if (!g_drv_helpers[i].gpa_name || atomic_load_explicit(g_drv_helpers[i].slot, memory_order_acquire))
            continue;
        int r = g_drv_helpers[i].gpa_ver_rule, qver = (r < 0) ? -r : (ver >= r ? ver : r);
        void* tmp = NULL;
        if ((fn1 ? fn1(g_drv_helpers[i].gpa_name, &tmp, qver, 0) : fn2(g_drv_helpers[i].gpa_name, &tmp, qver, 0, NULL))
                == 0
            && tmp)
            cbts_store_if_null(g_drv_helpers[i].slot, tmp);
    }
}

static CUresult cbts_exec_gpa(
    void* raw_v1, void* raw_v2, char const* symbol, void** pfn, int cudaVersion, uint64_t flags, void* symbolStatus)
{
    if (!raw_v1 && !raw_v2)
        return CBTS_CU_ERR_NOT_FOUND;
    cbts_gpa_v1_fn fn1 = NULL;
    cbts_gpa_v2_fn fn2 = NULL;
    if (raw_v1)
        memcpy(&fn1, &raw_v1, sizeof(fn1));
    else
        memcpy(&fn2, &raw_v2, sizeof(fn2));
    CUresult rc = fn1 ? fn1(symbol, pfn, cudaVersion, flags) : fn2(symbol, pfn, cudaVersion, flags, symbolStatus);
    if (rc == 0 && pfn && *pfn && atomic_load_explicit(&g_disabled, memory_order_acquire) == 0)
    {
        void* saved = *pfn;
        cbts_gpa_prefetch_helpers(fn1, fn2, cudaVersion);
        *pfn = cbts_interpose_driver_target(symbol, saved, cudaVersion, flags, 1);
    }
    return rc;
}

CBTS_DECL_POOL4(
    cuGPA_v1_dyn, CUresult, (char const* s, void** p, int v, uint64_t f), cbts_exec_gpa(raw, NULL, s, p, v, f, NULL));
CBTS_DRV_HOOK_POOL(cuGPA_v2_dyn, cuGetProcAddress_v2, (char const* s, void** p, int v, uint64_t f, void* st),
    cbts_exec_gpa(NULL, raw, s, p, v, f, st));

__attribute__((visibility("default"))) CUresult cuGetProcAddress(
    char const* symbol, void** pfn, int cudaVersion, uint64_t flags)
{
    static _Atomic(void*) s_v1 = NULL, s_v2 = NULL;
    void* raw_v1 = cbts_resolve_slot(&s_v1, "cuGetProcAddress", 1);
    void* raw_v2 = raw_v1 ? NULL : cbts_resolve_slot(&s_v2, "cuGetProcAddress_v2", 1);
    return cbts_exec_gpa(raw_v1, raw_v2, symbol, pfn, cudaVersion, flags, NULL);
}

__attribute__((visibility("default"))) void* dlsym(void* handle, char const* symbol)
{
    cbts_dlsym_fn real_fn = cbts_get_real_dlsym();
    if (!real_fn)
        return NULL;
    uintptr_t sym_addr = (uintptr_t) symbol;
    if (g_in_cbts_dlsym || atomic_load_explicit(&g_disabled, memory_order_acquire) != 0 || sym_addr == 0
        || handle == RTLD_NEXT || handle == RTLD_DEFAULT || strncmp(symbol, "cu", 2) != 0)
        return real_fn(handle, symbol);
    g_in_cbts_dlsym = 1;
    void* real_ptr = real_fn(handle, symbol);
    if (real_ptr && !cbts_is_self_addr(real_ptr))
    {
        for (size_t i = 0; i < sizeof(g_drv_helpers) / sizeof(g_drv_helpers[0]); ++i)
            cbts_store_if_null(g_drv_helpers[i].slot, cbts_real_dlsym(handle, g_drv_helpers[i].dlsym_name));
        if (strcmp(symbol, "cuGetProcAddress") == 0)
            real_ptr = cbts_bind_dyn_pool(&g_pool_cuGPA_v1_dyn, real_ptr);
        else if (strcmp(symbol, "cuGetProcAddress_v2") == 0)
            real_ptr = cbts_bind_dyn_pool(&g_pool_cuGPA_v2_dyn, real_ptr);
        else
            real_ptr = cbts_interpose_driver_target(symbol, real_ptr, 0, 0, 0);
    }
    g_in_cbts_dlsym = 0;
    return real_ptr;
}

/* --- Atomic, loss-checked process-exit spooler for unclaimed native children --- */

static uint64_t cbts_mix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t cbts_rand64(void)
{
    uint64_t val = 0;
    int got_urandom = 0, ufd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (ufd >= 0)
    {
        size_t off = 0;
        while (off < sizeof(val))
        {
            ssize_t r = read(ufd, (char*) &val + off, sizeof(val) - off);
            if (r > 0)
                off += (size_t) r;
            else if (r >= 0 || errno != EINTR)
                break;
        }
        close(ufd);
        got_urandom = (off == sizeof(val)) ? 1 : 0;
    }
#ifdef SYS_getrandom
    if (!got_urandom && syscall(SYS_getrandom, &val, sizeof(val), 0) == (long) sizeof(val))
        got_urandom = 1;
#endif
    struct timespec ts_mono = {0, 0}, ts_real = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &ts_mono);
    clock_gettime(CLOCK_REALTIME, &ts_real);
    uint64_t seq = atomic_fetch_add_explicit(&g_spool_seq, 1, memory_order_relaxed);
    uint64_t salt = cbts_mix64((uint64_t) ts_mono.tv_nsec ^ ((uint64_t) ts_mono.tv_sec << 32)
        ^ (uint64_t) ts_real.tv_nsec ^ ((uint64_t) getpid() << 16) ^ (uint64_t) (uintptr_t) &ufd ^ seq);
    return got_urandom ? (val ^ salt) : cbts_mix64(val ^ salt);
}

static void cbts_sanitize_stage_filename(char const* stage, char* out, size_t cap)
{
    size_t j = 0;
    for (size_t i = 0; stage && stage[i] && j + 1 < cap && j < 48; ++i)
    {
        unsigned char c = (unsigned char) stage[i];
        int ok = ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'
            || (c == '.' && j > 0));
        out[j++] = ok ? (char) c : '_';
    }
    if (j == 0)
        strcpy(out, "stage");
    else
        out[j] = '\0';
}

static void cbts_sanitize_header_line(char const* src, char* out, size_t cap)
{
    size_t j = 0;
    for (size_t i = 0; src && src[i] && j + 1 < cap; ++i)
        out[j++] = (src[i] == '\n' || src[i] == '\r') ? ' ' : src[i];
    out[j] = '\0';
}

__attribute__((destructor)) static void cbts_cuda_flush_unclaimed_spool(void)
{
    if (!cbts_is_active_owner())
        return;
    char const* spool_dir = getenv("CBTS_NATIVE_SPOOL_DIR");
    if (!spool_dir || !spool_dir[0])
        return;
    char const *stage_env = getenv("CBTS_STAGE"), *test_env = getenv("CBTS_TEST_ID");
    int has_stage = (stage_env && stage_env[0]) ? 1 : 0, has_test = (test_env && test_env[0]) ? 1 : 0;
    if (!has_stage && !has_test)
        return;
    char const* zero_env = getenv("CBTS_NATIVE_SPOOL_ZERO_HIT");
    if (!zero_env || !zero_env[0])
        zero_env = getenv("CBTS_EXPECT_NATIVE_SPOOL");
    int want_zero_receipt = (zero_env && strcmp(zero_env, "1") == 0
        && atomic_load_explicit(&g_drained_by_python, memory_order_acquire) == 0);
    if (atomic_load_explicit(&g_pending_count, memory_order_acquire) == 0
        && atomic_load_explicit(&g_overflow_taint, memory_order_acquire) == 0
        && atomic_load_explicit(&g_loss_taint, memory_order_acquire) == 0 && !want_zero_receipt)
        return;
    int saved_errno = errno;
    pthread_mutex_lock(&g_mu);
    size_t pending_cnt = atomic_load_explicit(&g_pending_count, memory_order_acquire);
    int had_ov = atomic_load_explicit(&g_overflow_taint, memory_order_acquire);
    int had_loss = atomic_load_explicit(&g_loss_taint, memory_order_acquire);
    if (pending_cnt == 0 && !had_ov && !had_loss && !want_zero_receipt)
    {
        pthread_mutex_unlock(&g_mu);
        errno = saved_errno;
        return;
    }

    char const* stage_str = has_stage ? stage_env : "stage";
    char stage_safe[64], stage_line[512], test_line[2048], tmp_path[4096], final_path[4096];
    cbts_sanitize_stage_filename(stage_str, stage_safe, sizeof(stage_safe));
    cbts_sanitize_header_line(stage_str, stage_line, sizeof(stage_line));
    cbts_sanitize_header_line(has_test ? test_env : "", test_line, sizeof(test_line));

    int pid = (int) getpid(), fd = -1, first_err = 0, published = 0;
    unsigned long long rnd = 0;
    for (int attempt = 0; attempt < 4; ++attempt)
    {
        rnd = (unsigned long long) cbts_rand64();
        int n
            = snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp-cbtsnative.%s.%d.%016llx", spool_dir, stage_safe, pid, rnd);
        if (n <= 0 || (size_t) n >= sizeof(tmp_path) || (size_t) n + 3 >= sizeof(final_path))
        {
            first_err = ENAMETOOLONG;
            break;
        }
        fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd >= 0 || errno != EEXIST)
        {
            if (fd < 0)
                first_err = errno ? errno : EIO;
            break;
        }
        first_err = EEXIST;
    }
    FILE* fp = (fd >= 0) ? fdopen(fd, "w") : NULL;
    if (!fp && fd >= 0)
    {
        first_err = errno ? errno : EIO;
        close(fd);
        unlink(tmp_path);
    }
    if (fp)
    {
        int ok = (fprintf(fp, "STAGE\t%s\nTEST\t%s\n", stage_line, test_line) >= 0);
        if (ok && had_ov)
            ok = (fprintf(fp, "__CBTS_OVERFLOW__\n") >= 0);
        if (ok && had_loss)
            ok = (fprintf(fp, "__CBTS_LOSS__\n") >= 0);
        if (ok && pending_cnt == 0 && !had_ov && !had_loss && want_zero_receipt)
            ok = (fprintf(fp, "__CBTS_FINAL__\n") >= 0);
        for (size_t i = 0; ok && i < CBTS_MAX_PENDING; ++i)
            if (g_pending_used[i] && g_pending[i][0] && fprintf(fp, "%s\n", g_pending[i]) < 0)
                ok = 0;
        if (ok && (fflush(fp) != 0 || ferror(fp)))
            ok = 0;
        if (!ok)
            first_err = errno ? errno : EIO;
        if (fclose(fp) != 0 && ok)
        {
            ok = 0;
            first_err = errno ? errno : EIO;
        }
        for (int attempt = 0; ok && attempt < 4; ++attempt)
        {
            if (attempt > 0)
                rnd = (unsigned long long) cbts_rand64();
            int n = snprintf(
                final_path, sizeof(final_path), "%s/.cbtsnative.%s.%d.%016llx.spool", spool_dir, stage_safe, pid, rnd);
            if (n <= 0 || (size_t) n >= sizeof(final_path))
            {
                first_err = ENAMETOOLONG;
                break;
            }
            if (link(tmp_path, final_path) == 0)
            {
                published = 1;
                break;
            }
            if (errno != EEXIST)
            {
                first_err = errno ? errno : EIO;
                break;
            }
            first_err = EEXIST;
        }
        unlink(tmp_path);
    }
    if (published)
    {
        memset(g_pending_used, 0, sizeof(g_pending_used));
        atomic_store_explicit(&g_pending_count, 0, memory_order_release);
        atomic_store_explicit(&g_overflow_taint, 0, memory_order_release);
        atomic_store_explicit(&g_loss_taint, 0, memory_order_release);
        pthread_mutex_unlock(&g_mu);
    }
    else
    {
        pthread_mutex_unlock(&g_mu);
        static atomic_int s_warned = 0;
        int expected = 0, ec = first_err ? first_err : EIO;
        if (atomic_compare_exchange_strong(&s_warned, &expected, 1))
        {
            char msg[512];
            int n = snprintf(msg, sizeof(msg),
                "[cbts_cuda_hook] warning: failed to publish native spool in '%s' (errno=%d: %s)\n", spool_dir, ec,
                strerror(ec));
            if (n > 0)
            {
                ssize_t wr = write(STDERR_FILENO, msg, ((size_t) n < sizeof(msg)) ? (size_t) n : (sizeof(msg) - 1));
                (void) wr;
            }
        }
    }
    errno = saved_errno;
}
