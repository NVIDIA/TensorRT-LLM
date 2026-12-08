# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression tests for production nvshmem_transport_ibgda device enumeration and cleanup."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_STUB_IBV_C = r"""
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int idx;
    int is_open;
    char name[64];
} stub_ibv_device;

static int g_num_devices = 0;
static int g_get_list = 0, g_free_list = 0;
static int g_open = 0, g_close = 0, g_bad_close = 0;
static int g_query_dev = 0, g_max_idx = -1;
static stub_ibv_device *g_devices = NULL;
static stub_ibv_device **g_list = NULL;

static int env_int(const char *key, int fallback) {
    const char *val = getenv(key);
    return val ? atoi(val) : fallback;
}

static void note_idx(int idx) {
    if (idx > g_max_idx) g_max_idx = idx;
}

void **ibv_get_device_list(int *num_devices) {
    g_get_list++;
    g_num_devices = env_int("STUB_IBV_NUM_DEVICES", 0);
    int fail_idx = env_int("STUB_IBV_FAIL_QUERY_IDX", -1);
    if (num_devices) *num_devices = g_num_devices;

    g_devices = (stub_ibv_device *)calloc((size_t)(g_num_devices > 0 ? g_num_devices : 1),
                                          sizeof(stub_ibv_device));
    g_list = (stub_ibv_device **)calloc((size_t)(g_num_devices + 1), sizeof(stub_ibv_device *));
    for (int idx = 0; idx < g_num_devices; idx++) {
        g_devices[idx].idx = idx;
        snprintf(g_devices[idx].name, sizeof(g_devices[idx].name),
                 idx == fail_idx ? "mlx5_%d" : "rdmap%ds0", idx);
        g_list[idx] = &g_devices[idx];
    }
    return (void **)g_list;
}

void ibv_free_device_list(void **list) {
    if (list && list == (void **)g_list) {
        g_free_list++;
        free(g_list);
        free(g_devices);
        g_list = NULL;
        g_devices = NULL;
    }
}

const char *ibv_get_device_name(void *dev) {
    if (!dev) return NULL;
    stub_ibv_device *entry = (stub_ibv_device *)dev;
    note_idx(entry->idx);
    return entry->name;
}

void *ibv_open_device(void *dev) {
    if (!dev) return NULL;
    stub_ibv_device *entry = (stub_ibv_device *)dev;
    note_idx(entry->idx);
    entry->is_open = 1;
    g_open++;
    return dev;
}

int ibv_close_device(void *ctx) {
    stub_ibv_device *entry = (stub_ibv_device *)ctx;
    if (!entry || !entry->is_open) {
        g_bad_close++;
        return -1;
    }
    entry->is_open = 0;
    g_close++;
    return 0;
}

int ibv_query_device(void *ctx, void *attr) {
    (void)ctx; (void)attr;
    g_query_dev++;
    return -1;
}

int ibv_fork_init(void) { return 0; }
void *ibv_create_ah(void *pd, void *attr) { (void)pd; (void)attr; return NULL; }
int ibv_query_port(void *ctx, unsigned char port, void *attr) {
    (void)ctx; (void)port; (void)attr; return -1;
}
void *ibv_alloc_pd(void *ctx) { (void)ctx; return NULL; }
void *ibv_reg_mr(void *pd, void *addr, size_t len, int acc) {
    (void)pd; (void)addr; (void)len; (void)acc; return NULL;
}
void *ibv_reg_dmabuf_mr(void *pd, unsigned long long off, size_t len, unsigned long long iova,
                        int fd, int acc) {
    (void)pd; (void)off; (void)len; (void)iova; (void)fd; (void)acc; return NULL;
}
int ibv_dereg_mr(void *mr) { (void)mr; return 0; }
void *ibv_create_cq(void *ctx, int cqe, void *cctx, void *ch, int vec) {
    (void)ctx; (void)cqe; (void)cctx; (void)ch; (void)vec; return NULL;
}
void *ibv_create_qp(void *pd, void *attr) { (void)pd; (void)attr; return NULL; }
void *ibv_create_srq(void *pd, void *attr) { (void)pd; (void)attr; return NULL; }
int ibv_dealloc_pd(void *pd) { (void)pd; return 0; }
int ibv_modify_qp(void *qp, void *attr, int mask) {
    (void)qp; (void)attr; (void)mask; return 0;
}
int ibv_query_gid(void *ctx, unsigned char port, int idx, void *gid) {
    (void)ctx; (void)port; (void)idx; (void)gid; return -1;
}
int ibv_destroy_qp(void *qp) { (void)qp; return 0; }
int ibv_destroy_cq(void *cq) { (void)cq; return 0; }
int ibv_destroy_srq(void *srq) { (void)srq; return 0; }
int ibv_destroy_ah(void *ah) { (void)ah; return 0; }

__attribute__((destructor)) static void report_stats(void) {
    printf("IBV_STATS get_list=%d free_list=%d open=%d close=%d bad_close=%d query_dev=%d max_idx=%d\n",
           g_get_list, g_free_list, g_open, g_close, g_bad_close, g_query_dev, g_max_idx);
    fflush(stdout);
}
"""

_STUB_MLX5_C = r"""
#include <stddef.h>
int mlx5dv_init_obj(void *obj, unsigned long long type) { (void)obj; (void)type; return -1; }
void *mlx5dv_create_qp(void *ctx, void *qp, void *attr) { (void)ctx; (void)qp; (void)attr; return NULL; }
void *mlx5dv_devx_alloc_uar(void *ctx, unsigned int flags) { (void)ctx; (void)flags; return NULL; }
void mlx5dv_devx_free_uar(void *uar) { (void)uar; }
int mlx5dv_devx_general_cmd(void *ctx, const void *in, size_t inlen, void *out, size_t outlen) {
    (void)ctx; (void)in; (void)inlen; (void)out; (void)outlen; return -1;
}
void *mlx5dv_devx_obj_create(void *ctx, const void *in, size_t inlen, void *out, size_t outlen) {
    (void)ctx; (void)in; (void)inlen; (void)out; (void)outlen; return NULL;
}
int mlx5dv_devx_obj_destroy(void *obj) { (void)obj; return 0; }
int mlx5dv_devx_obj_modify(void *obj, const void *in, size_t inlen, void *out, size_t outlen) {
    (void)obj; (void)in; (void)inlen; (void)out; (void)outlen; return -1;
}
int mlx5dv_devx_query_eqn(void *ctx, unsigned int vec, unsigned int *eqn) {
    (void)ctx; (void)vec; (void)eqn; return -1;
}
int mlx5dv_devx_umem_dereg(void *umem) { (void)umem; return 0; }
void *mlx5dv_devx_umem_reg(void *ctx, void *addr, size_t size, unsigned int access) {
    (void)ctx; (void)addr; (void)size; (void)access; return NULL;
}
void *mlx5dv_devx_umem_reg_ex(void *ctx, void *in) { (void)ctx; (void)in; return NULL; }
"""

_STUB_MLX5_MAP = """\
MLX5_1.2 { global: mlx5dv_init_obj; };
MLX5_1.3 { global: mlx5dv_create_qp; } MLX5_1.2;
MLX5_1.7 {
    global:
        mlx5dv_devx_alloc_uar; mlx5dv_devx_free_uar; mlx5dv_devx_general_cmd;
        mlx5dv_devx_obj_create; mlx5dv_devx_obj_destroy; mlx5dv_devx_obj_modify;
        mlx5dv_devx_query_eqn; mlx5dv_devx_umem_dereg; mlx5dv_devx_umem_reg;
} MLX5_1.3;
MLX5_1.19 { global: mlx5dv_devx_umem_reg_ex; } MLX5_1.7;
"""

_DRIVER_C = r"""
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

typedef int (*nvshmemt_init_fn)(void **transport, void *cuda_fn_table, int api_version);

static int stub_cu_ctx_get_device(int *dev) { *dev = 0; return 0; }
static int stub_cu_device_get_attribute(int *pi, int attrib, int dev) {
    (void)attrib; (void)dev; *pi = 1; return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    void *handle = dlopen(argv[1], RTLD_LAZY);
    if (!handle) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
        return 3;
    }
    nvshmemt_init_fn init_fn = (nvshmemt_init_fn)dlsym(handle, "nvshmemt_init");
    if (!init_fn) {
        fprintf(stderr, "dlsym(nvshmemt_init) failed: %s\n", dlerror());
        return 4;
    }

    void *cuda_fn_table[64] = {0};
    cuda_fn_table[0] = (void *)stub_cu_ctx_get_device;
    cuda_fn_table[3] = (void *)stub_cu_device_get_attribute;

    void *transport = NULL;
    int rc = init_fn(&transport, cuda_fn_table, atoi(argv[2]));

    void *still_loaded = dlopen("libibverbs.so.1", RTLD_LAZY | RTLD_NOLOAD);
    int ibv_loaded = still_loaded != NULL;
    if (still_loaded) dlclose(still_loaded);

    printf("DRIVER_RESULT rc=%d transport_null=%d ibv_loaded=%d\n",
           rc, transport == NULL ? 1 : 0, ibv_loaded);
    fflush(stdout);
    dlclose(handle);
    return 0;
}
"""

_FWD_IBV_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <infiniband/verbs.h>
#undef ibv_query_port
#undef ibv_reg_mr
#undef ibv_reg_dmabuf_mr
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *g_real = NULL;
static struct ibv_device **g_real_list = NULL;
static struct ibv_device **g_ret_list = NULL;
static int g_using_dup_list = 0;
static struct ibv_pd *g_first_pd = NULL;
static struct ibv_context *g_first_pd_ctx = NULL;
static int g_get_list = 0, g_free_list = 0;
static int g_open = 0, g_close = 0, g_failed_pd_ctx_close_attempts = 0;
static int g_alloc_pd = 0, g_dealloc_pd_attempts = 0, g_dealloc_pd_ok = 0;
static int g_max_port = 0;

static int env_int(const char *key, int fallback) {
    const char *val = getenv(key);
    return val ? atoi(val) : fallback;
}

static void *real_sym(const char *name) {
    if (!g_real) {
        const char *path = getenv("FWD_REAL_IBV_PATH");
        if (!path || path[0] != '/') {
            return NULL;
        }
        g_real = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    }
    return g_real ? dlsym(g_real, name) : NULL;
}

struct ibv_device **ibv_get_device_list(int *num_devices) {
    struct ibv_device **(*fn)(int *) = real_sym("ibv_get_device_list");
    const char *(*name_fn)(struct ibv_device *) = real_sym("ibv_get_device_name");
    g_get_list++;
    int real_n = 0;
    g_real_list = fn ? fn(&real_n) : NULL;
    g_ret_list = g_real_list;
    g_using_dup_list = 0;
    const char *dup_name = getenv("FWD_DUP_DEV");
    if (dup_name && dup_name[0] != '\0' && g_real_list && name_fn) {
        struct ibv_device *match = NULL;
        for (int idx = 0; idx < real_n; idx++) {
            const char *dev_name = name_fn(g_real_list[idx]);
            if (dev_name && strcmp(dev_name, dup_name) == 0) {
                match = g_real_list[idx];
                break;
            }
        }
        if (match) {
            struct ibv_device **dup =
                (struct ibv_device **)calloc(3, sizeof(struct ibv_device *));
            if (dup) {
                dup[0] = match;
                dup[1] = match;
                dup[2] = NULL;
                g_ret_list = dup;
                g_using_dup_list = 1;
                if (num_devices) *num_devices = 2;
                return g_ret_list;
            }
        }
    }
    if (num_devices) *num_devices = real_n;
    return g_ret_list;
}

void ibv_free_device_list(struct ibv_device **list) {
    void (*fn)(struct ibv_device **) = real_sym("ibv_free_device_list");
    if (list && list == g_ret_list) {
        g_free_list++;
        if (g_using_dup_list) {
            free(g_ret_list);
            g_ret_list = NULL;
            g_using_dup_list = 0;
            if (fn && g_real_list) {
                fn(g_real_list);
                g_real_list = NULL;
            }
            return;
        }
        g_ret_list = NULL;
        g_real_list = NULL;
    }
    if (fn) fn(list);
}

const char *ibv_get_device_name(struct ibv_device *dev) {
    const char *(*fn)(struct ibv_device *) = real_sym("ibv_get_device_name");
    return fn ? fn(dev) : NULL;
}

struct ibv_context *ibv_open_device(struct ibv_device *dev) {
    struct ibv_context *(*fn)(struct ibv_device *) = real_sym("ibv_open_device");
    struct ibv_context *ctx = fn ? fn(dev) : NULL;
    if (ctx) g_open++;
    return ctx;
}

int ibv_close_device(struct ibv_context *ctx) {
    int (*fn)(struct ibv_context *) = real_sym("ibv_close_device");
    if (env_int("FWD_FAIL_FIRST_PD", 0) && ctx && ctx == g_first_pd_ctx) {
        g_failed_pd_ctx_close_attempts++;
    }
    int rc = fn ? fn(ctx) : -1;
    if (rc == 0) g_close++;
    return rc;
}

int ibv_query_device(struct ibv_context *ctx, struct ibv_device_attr *attr) {
    int (*fn)(struct ibv_context *, struct ibv_device_attr *) = real_sym("ibv_query_device");
    int rc = fn ? fn(ctx, attr) : -1;
    int fake_ports = env_int("FWD_FAKE_PORTS", 0);
    if (rc == 0 && fake_ports > 0 && attr) {
        attr->phys_port_cnt = (uint8_t)fake_ports;
    }
    return rc;
}

int ibv_query_port(struct ibv_context *ctx, uint8_t port_num, struct _compat_ibv_port_attr *attr) {
    if ((int)port_num > g_max_port) g_max_port = (int)port_num;
    int fake_ports = env_int("FWD_FAKE_PORTS", 0);
    if (fake_ports > 0 && port_num > 4) {
        return -1;
    }
    if (fake_ports > 0 && port_num >= 2 && port_num <= 4) {
        struct ibv_port_attr *port_attr = (struct ibv_port_attr *)attr;
        if (port_attr) {
            memset(port_attr, 0, sizeof(*port_attr));
            port_attr->state = IBV_PORT_DOWN;
        }
        return 0;
    }
    int (*fn)(struct ibv_context *, uint8_t, struct _compat_ibv_port_attr *) =
        real_sym("ibv_query_port");
    return fn ? fn(ctx, port_num, attr) : -1;
}

struct ibv_pd *ibv_alloc_pd(struct ibv_context *ctx) {
    struct ibv_pd *(*fn)(struct ibv_context *) = real_sym("ibv_alloc_pd");
    struct ibv_pd *pd = fn ? fn(ctx) : NULL;
    if (pd) {
        g_alloc_pd++;
        if (!g_first_pd) {
            g_first_pd = pd;
            g_first_pd_ctx = ctx;
        }
    }
    return pd;
}

int ibv_dealloc_pd(struct ibv_pd *pd) {
    int (*fn)(struct ibv_pd *) = real_sym("ibv_dealloc_pd");
    g_dealloc_pd_attempts++;
    if (env_int("FWD_FAIL_FIRST_PD", 0) && pd && pd == g_first_pd) {
        return EBUSY;
    }
    int rc = fn ? fn(pd) : -1;
    if (rc == 0) g_dealloc_pd_ok++;
    return rc;
}

int ibv_fork_init(void) {
    int (*fn)(void) = real_sym("ibv_fork_init");
    return fn ? fn() : 0;
}
struct ibv_ah *ibv_create_ah(struct ibv_pd *pd, struct ibv_ah_attr *attr) {
    struct ibv_ah *(*fn)(struct ibv_pd *, struct ibv_ah_attr *) = real_sym("ibv_create_ah");
    return fn ? fn(pd, attr) : NULL;
}
struct ibv_mr *ibv_reg_mr(struct ibv_pd *pd, void *addr, size_t len, int acc) {
    struct ibv_mr *(*fn)(struct ibv_pd *, void *, size_t, int) = real_sym("ibv_reg_mr");
    return fn ? fn(pd, addr, len, acc) : NULL;
}
struct ibv_mr *ibv_reg_dmabuf_mr(struct ibv_pd *pd, uint64_t off, size_t len, uint64_t iova,
                                 int fd, int acc) {
    struct ibv_mr *(*fn)(struct ibv_pd *, uint64_t, size_t, uint64_t, int, int) =
        real_sym("ibv_reg_dmabuf_mr");
    return fn ? fn(pd, off, len, iova, fd, acc) : NULL;
}
int ibv_dereg_mr(struct ibv_mr *mr) {
    int (*fn)(struct ibv_mr *) = real_sym("ibv_dereg_mr");
    return fn ? fn(mr) : 0;
}
struct ibv_cq *ibv_create_cq(struct ibv_context *ctx, int cqe, void *cctx,
                             struct ibv_comp_channel *ch, int vec) {
    struct ibv_cq *(*fn)(struct ibv_context *, int, void *, struct ibv_comp_channel *, int) =
        real_sym("ibv_create_cq");
    return fn ? fn(ctx, cqe, cctx, ch, vec) : NULL;
}
struct ibv_qp *ibv_create_qp(struct ibv_pd *pd, struct ibv_qp_init_attr *attr) {
    struct ibv_qp *(*fn)(struct ibv_pd *, struct ibv_qp_init_attr *) = real_sym("ibv_create_qp");
    return fn ? fn(pd, attr) : NULL;
}
struct ibv_srq *ibv_create_srq(struct ibv_pd *pd, struct ibv_srq_init_attr *attr) {
    struct ibv_srq *(*fn)(struct ibv_pd *, struct ibv_srq_init_attr *) = real_sym("ibv_create_srq");
    return fn ? fn(pd, attr) : NULL;
}
int ibv_modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *attr, int mask) {
    int (*fn)(struct ibv_qp *, struct ibv_qp_attr *, int) = real_sym("ibv_modify_qp");
    return fn ? fn(qp, attr, mask) : 0;
}
int ibv_query_gid(struct ibv_context *ctx, uint8_t port, int idx, union ibv_gid *gid) {
    int (*fn)(struct ibv_context *, uint8_t, int, union ibv_gid *) = real_sym("ibv_query_gid");
    return fn ? fn(ctx, port, idx, gid) : -1;
}
int ibv_destroy_qp(struct ibv_qp *qp) {
    int (*fn)(struct ibv_qp *) = real_sym("ibv_destroy_qp");
    return fn ? fn(qp) : 0;
}
int ibv_destroy_cq(struct ibv_cq *cq) {
    int (*fn)(struct ibv_cq *) = real_sym("ibv_destroy_cq");
    return fn ? fn(cq) : 0;
}
int ibv_destroy_srq(struct ibv_srq *srq) {
    int (*fn)(struct ibv_srq *) = real_sym("ibv_destroy_srq");
    return fn ? fn(srq) : 0;
}
int ibv_destroy_ah(struct ibv_ah *ah) {
    int (*fn)(struct ibv_ah *) = real_sym("ibv_destroy_ah");
    return fn ? fn(ah) : 0;
}

__attribute__((destructor)) static void report_fwd_stats(void) {
    printf("FWD_STATS get_list=%d free_list=%d open=%d close=%d alloc_pd=%d "
           "dealloc_pd_attempts=%d dealloc_pd_ok=%d max_port=%d "
           "failed_pd_ctx_close_attempts=%d\n",
           g_get_list, g_free_list, g_open, g_close, g_alloc_pd,
           g_dealloc_pd_attempts, g_dealloc_pd_ok, g_max_port,
           g_failed_pd_ctx_close_attempts);
    fflush(stdout);
    if (g_real) dlclose(g_real);
}
"""

_DL_REDIRECT_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

void *dlopen(const char *filename, int flags) {
    static void *(*real_dlopen)(const char *, int) = NULL;
    if (!real_dlopen) real_dlopen = dlsym(RTLD_NEXT, "dlopen");
    const char *fwd = getenv("FWD_IBV_SO_PATH");
    if (fwd && filename && strcmp(filename, "libibverbs.so.1") == 0) {
        return real_dlopen(fwd, flags);
    }
    return real_dlopen(filename, flags);
}
"""

_MLX5_DRIVER_C = r"""
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

struct nvshmem_transport_host_ops_pub {
    void *can_reach_peer;
    void *connect_endpoints;
    void *get_mem_handle;
    void *release_mem_handle;
    int (*finalize)(void *transport);
    void *show_info;
    void *progress;
    void *rma;
    void *amo;
    void *fence;
    void *quiet;
    void *enforce_cst;
    void *enforce_cst_at_target;
    void *add_device_remote_mem_handles;
};

struct nvshmem_transport_pub {
    int api_version;
    int type;
    int *cap;
    struct nvshmem_transport_host_ops_pub host_ops;
    void *boot_handle;
    void *state;
    void *type_specific_shared_state;
    void *cache_handle;
    char **device_pci_paths;
    int attr;
    int n_devices;
};

typedef int (*nvshmemt_init_fn)(void **transport, void *cuda_fn_table, int api_version);

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const char *so_path = argv[1];
    int api_version = atoi(argv[2]);
    const char *fwd_so = argv[3];

    void *libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!libcuda) {
        fprintf(stderr, "dlopen(libcuda.so.1) failed: %s\n", dlerror());
        return 3;
    }
    int (*cuInit_fn)(unsigned int) = dlsym(libcuda, "cuInit");
    int (*cuDeviceGet_fn)(int *, int) = dlsym(libcuda, "cuDeviceGet");
    int (*cuPrimaryRetain_fn)(void **, int) = dlsym(libcuda, "cuDevicePrimaryCtxRetain");
    int (*cuCtxSetCurrent_fn)(void *) = dlsym(libcuda, "cuCtxSetCurrent");
    int dev = 0;
    void *ctx = NULL;
    if (!cuInit_fn || cuInit_fn(0) != 0 || cuDeviceGet_fn(&dev, 0) != 0 ||
        cuPrimaryRetain_fn(&ctx, dev) != 0 || cuCtxSetCurrent_fn(ctx) != 0) {
        fprintf(stderr, "CUDA primary context init failed\n");
        return 4;
    }

    const char *syms[15] = {
        "cuCtxGetDevice", "cuCtxSynchronize", "cuDeviceGet", "cuDeviceGetAttribute",
        "cuPointerSetAttribute", "cuModuleGetGlobal", "cuGetErrorString", "cuGetErrorName",
        "cuCtxSetCurrent", "cuDevicePrimaryCtxRetain", "cuCtxGetCurrent", "cuCtxGetFlags",
        "cuCtxSetFlags", "cuFlushGPUDirectRDMAWrites", "cuMemGetHandleForAddressRange",
    };
    void *cuda_fn_table[64] = {0};
    for (int idx = 0; idx < 15; idx++) {
        cuda_fn_table[idx] = dlsym(libcuda, syms[idx]);
    }

    void *handle = dlopen(so_path, RTLD_LAZY);
    if (!handle) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
        return 5;
    }
    nvshmemt_init_fn init_fn = (nvshmemt_init_fn)dlsym(handle, "nvshmemt_init");
    if (!init_fn) {
        fprintf(stderr, "dlsym(nvshmemt_init) failed: %s\n", dlerror());
        return 6;
    }

    void *transport = NULL;
    int init_rc = init_fn(&transport, cuda_fn_table, api_version);
    int n_devices = -1;
    int finalize_rc = -999;
    if (init_rc == 0 && transport != NULL) {
        struct nvshmem_transport_pub *pub = (struct nvshmem_transport_pub *)transport;
        n_devices = pub->n_devices;
        finalize_rc = pub->host_ops.finalize(transport);
    }

    void *still_loaded = dlopen(fwd_so, RTLD_LAZY | RTLD_NOLOAD);
    int ibv_loaded = still_loaded != NULL;
    if (still_loaded) dlclose(still_loaded);

    printf("MLX5_RESULT init_rc=%d n_devices=%d finalize_rc=%d ibv_loaded=%d\n",
           init_rc, n_devices, finalize_rc, ibv_loaded);
    fflush(stdout);
    dlclose(handle);
    return 0;
}
"""


def _find_production_ibgda_so() -> tuple[Path, int]:
    import tensorrt_llm

    nvshmem_dir = Path(tensorrt_llm.__file__).resolve().parent / "libs" / "nvshmem"
    candidates = sorted(nvshmem_dir.glob("nvshmem_transport_ibgda.so.*"))
    if not candidates:
        pytest.skip(f"nvshmem_transport_ibgda.so.* not present under {nvshmem_dir}")
    so_path = candidates[0]
    match = re.search(r"\.so\.(\d+)$", so_path.name)
    assert match is not None, f"Unexpected transport plugin filename: {so_path.name}"
    return so_path, int(match.group(1)) * 10000


def _active_mlx5_devices() -> list[str]:
    ib_root = Path("/sys/class/infiniband")
    if not ib_root.is_dir():
        return []
    active: list[str] = []
    for entry in sorted(ib_root.iterdir()):
        name = entry.name
        if not name.startswith("mlx5_") or "bond" in name:
            continue
        state_file = entry / "ports" / "1" / "state"
        link_file = entry / "ports" / "1" / "link_layer"
        if not state_file.is_file() or not link_file.is_file():
            continue
        state = state_file.read_text(encoding="utf-8", errors="ignore")
        link = link_file.read_text(encoding="utf-8", errors="ignore").strip()
        if "ACTIVE" in state and link in ("InfiniBand", "Ethernet"):
            active.append(name)
    return active


def _find_real_libibverbs(
    candidates: tuple[str, ...] = (
        "/usr/lib/x86_64-linux-gnu/libibverbs.so.1",
        "/usr/lib/aarch64-linux-gnu/libibverbs.so.1",
        "/usr/lib64/libibverbs.so.1",
    ),
) -> str:
    for candidate in candidates:
        path = Path(candidate)
        if path.is_absolute() and path.is_file():
            return str(path.resolve())
    ldconfig = shutil.which("ldconfig") or "/sbin/ldconfig"
    if Path(ldconfig).is_file():
        res = subprocess.run([ldconfig, "-p"], capture_output=True, text=True, check=False)
        for line in res.stdout.splitlines():
            if "libibverbs.so.1 " in line and "=>" in line:
                resolved = Path(line.split("=>", 1)[1].strip())
                if resolved.is_absolute() and resolved.is_file():
                    return str(resolved.resolve())
    pytest.skip("Absolute path to system libibverbs.so.1 not found")


def _parse_kv_output(stdout: str, prefixes: tuple[str, ...]) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for line in stdout.splitlines():
        if line.startswith(prefixes):
            for token in line.split()[1:]:
                key, value = token.split("=", 1)
                parsed[key] = int(value)
    return parsed


@pytest.fixture(scope="module")
def ibgda_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path, int]:
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("C compiler not available")

    so_path, api_version = _find_production_ibgda_so()
    work_dir = tmp_path_factory.mktemp("ibgda_enum_harness")

    ibv_c = work_dir / "stub_ibv.c"
    mlx5_c = work_dir / "stub_mlx5.c"
    mlx5_map = work_dir / "stub_mlx5.map"
    driver_c = work_dir / "driver.c"
    ibv_c.write_text(_STUB_IBV_C, encoding="utf-8")
    mlx5_c.write_text(_STUB_MLX5_C, encoding="utf-8")
    mlx5_map.write_text(_STUB_MLX5_MAP, encoding="utf-8")
    driver_c.write_text(_DRIVER_C, encoding="utf-8")

    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            "-Wl,-soname,libibverbs.so.1",
            str(ibv_c),
            "-o",
            str(work_dir / "libibverbs.so.1"),
        ],
        check=True,
    )
    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            "-Wl,-soname,libmlx5.so.1",
            f"-Wl,--version-script,{mlx5_map}",
            str(mlx5_c),
            "-o",
            str(work_dir / "libmlx5.so.1"),
        ],
        check=True,
    )
    driver_bin = work_dir / "driver"
    subprocess.run([compiler, str(driver_c), "-ldl", "-o", str(driver_bin)], check=True)
    return driver_bin, work_dir, so_path, api_version


@pytest.fixture(scope="module")
def mlx5_harness(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path, Path, int, str, list[str]]:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for live mlx5 IBGDA tests")
    devices = _active_mlx5_devices()
    if not devices:
        pytest.skip("No active mlx5 InfiniBand/RoCE device available on this host")
    if not Path("/usr/include/infiniband/verbs.h").is_file():
        pytest.skip("infiniband/verbs.h header not available")
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("C compiler not available")

    real_ibv = _find_real_libibverbs()
    so_path, api_version = _find_production_ibgda_so()
    work_dir = tmp_path_factory.mktemp("ibgda_mlx5_harness")

    fwd_c = work_dir / "fwd_ibv.c"
    redir_c = work_dir / "dl_redirect.c"
    drv_c = work_dir / "mlx5_driver.c"
    fwd_c.write_text(_FWD_IBV_C, encoding="utf-8")
    redir_c.write_text(_DL_REDIRECT_C, encoding="utf-8")
    drv_c.write_text(_MLX5_DRIVER_C, encoding="utf-8")

    fwd_so = work_dir / "libibv_fwd.so"
    redir_so = work_dir / "libdl_redirect.so"
    drv_bin = work_dir / "mlx5_driver"
    subprocess.run(
        [compiler, "-shared", "-fPIC", str(fwd_c), "-ldl", "-o", str(fwd_so)],
        check=True,
    )
    subprocess.run(
        [compiler, "-shared", "-fPIC", str(redir_c), "-ldl", "-o", str(redir_so)],
        check=True,
    )
    subprocess.run([compiler, str(drv_c), "-ldl", "-o", str(drv_bin)], check=True)
    return drv_bin, fwd_so, redir_so, so_path, api_version, real_ibv, devices


def _run_enum_case(
    ibgda_harness: tuple[Path, Path, Path, int],
    *,
    num_devices: int,
    fail_query_idx: int = -1,
) -> dict[str, int]:
    driver_bin, stub_dir, so_path, api_version = ibgda_harness
    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{stub_dir}:{existing_ld}" if existing_ld else str(stub_dir)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["STUB_IBV_NUM_DEVICES"] = str(num_devices)
    env["STUB_IBV_FAIL_QUERY_IDX"] = str(fail_query_idx)

    proc = subprocess.run(
        [str(driver_bin), str(so_path), str(api_version)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"driver exited with {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    parsed = _parse_kv_output(proc.stdout, ("DRIVER_RESULT ", "IBV_STATS "))
    assert "rc" in parsed and "get_list" in parsed, (
        f"Missing expected output markers\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return parsed


def _run_mlx5_case(
    mlx5_harness: tuple[Path, Path, Path, Path, int, str, list[str]],
    *,
    extra_env: dict[str, str],
) -> dict[str, int]:
    drv_bin, fwd_so, redir_so, so_path, api_version, real_ibv, _ = mlx5_harness
    env = os.environ.copy()
    env.pop("NVSHMEM_HCA_LIST", None)
    env.pop("NVSHMEM_HCA_PE_MAPPING", None)
    env.pop("FWD_DUP_DEV", None)
    env.pop("FWD_FAKE_PORTS", None)
    env.pop("FWD_FAIL_FIRST_PD", None)
    env["FWD_REAL_IBV_PATH"] = real_ibv
    env["FWD_IBV_SO_PATH"] = str(fwd_so)
    existing_preload = env.get("LD_PRELOAD", "")
    env["LD_PRELOAD"] = f"{redir_so}:{existing_preload}" if existing_preload else str(redir_so)
    env.update(extra_env)

    proc = subprocess.run(
        [str(drv_bin), str(so_path), str(api_version), str(fwd_so)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"mlx5_driver exited with {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    parsed = _parse_kv_output(proc.stdout, ("MLX5_RESULT ", "FWD_STATS "))
    assert "init_rc" in parsed and "get_list" in parsed, (
        f"Missing expected output markers\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return parsed


def _assert_clean_fallback(stats: dict[str, int]) -> None:
    assert stats["rc"] != 0
    assert stats["transport_null"] == 1
    assert stats["bad_close"] == 0
    assert stats["open"] == stats["close"]
    assert stats["get_list"] >= 1
    assert stats["free_list"] == stats["get_list"]
    assert stats["ibv_loaded"] == 0


@pytest.mark.cpu_only
def test_more_than_max_hcas_fallback_cleans_up(
    ibgda_harness: tuple[Path, Path, Path, int],
) -> None:
    """Hosts with >16 non-mlx5 RDMA devices must fail cleanly without overflow or leaks."""
    stats = _run_enum_case(ibgda_harness, num_devices=64)
    _assert_clean_fallback(stats)
    assert stats["max_idx"] == 63


@pytest.mark.cpu_only
def test_mid_enumeration_error_cleans_up(
    ibgda_harness: tuple[Path, Path, Path, int],
) -> None:
    """An ibv_query_device failure past index 15 must release opened handles and device list."""
    stats = _run_enum_case(ibgda_harness, num_devices=24, fail_query_idx=18)
    _assert_clean_fallback(stats)
    assert stats["query_dev"] >= 1
    assert stats["open"] >= 1
    assert stats["max_idx"] >= 18


@pytest.mark.cpu_only
def test_small_device_count_releases_enumeration_resources(
    ibgda_harness: tuple[Path, Path, Path, int],
) -> None:
    """Fallback with <=16 devices must still free the device list and unload libibverbs."""
    stats = _run_enum_case(ibgda_harness, num_devices=4)
    _assert_clean_fallback(stats)
    assert stats["max_idx"] == 3


def test_mlx5_port_clamp_and_finalize(
    mlx5_harness: tuple[Path, Path, Path, Path, int, str, list[str]],
) -> None:
    """A device reporting >MAX_NUM_PORTS (4) must clamp port queries to 4 and finalize cleanly."""
    dev0 = mlx5_harness[6][0]
    stats = _run_mlx5_case(
        mlx5_harness,
        extra_env={"NVSHMEM_HCA_LIST": dev0, "FWD_FAKE_PORTS": "6"},
    )
    assert stats["init_rc"] == 0
    assert stats["max_port"] == 4
    assert stats["n_devices"] == 1
    assert stats["finalize_rc"] == 0
    assert stats["alloc_pd"] == 1
    assert stats["dealloc_pd_ok"] == 1
    assert stats["open"] == stats["close"]
    assert stats["get_list"] >= 1
    assert stats["free_list"] == stats["get_list"]
    assert stats["ibv_loaded"] == 0


def test_mlx5_mapping_growth_and_finalize(
    mlx5_harness: tuple[Path, Path, Path, Path, int, str, list[str]],
) -> None:
    """Replicated HCA-to-PE mappings above MAX_NUM_PES_PER_NODE (32) must grow and finalize once."""
    dev0 = mlx5_harness[6][0]
    stats = _run_mlx5_case(
        mlx5_harness,
        extra_env={"NVSHMEM_HCA_PE_MAPPING": f"{dev0}:1:40"},
    )
    assert stats["init_rc"] == 0
    assert stats["n_devices"] == 40
    assert stats["finalize_rc"] == 0
    assert stats["alloc_pd"] == 1
    assert stats["dealloc_pd_attempts"] == 1
    assert stats["dealloc_pd_ok"] == 1
    assert stats["open"] == stats["close"]
    assert stats["get_list"] >= 1
    assert stats["free_list"] == stats["get_list"]
    assert stats["ibv_loaded"] == 0


def test_mlx5_finalize_error_cleans_up_remaining_devices(
    mlx5_harness: tuple[Path, Path, Path, Path, int, str, list[str]],
) -> None:
    """A dealloc_pd failure on one device must still preserve error and clean up independent ones."""
    devices = mlx5_harness[6]
    if len(devices) >= 2:
        extra_env = {
            "NVSHMEM_HCA_LIST": f"{devices[0]}:1,{devices[1]}:1",
            "FWD_FAIL_FIRST_PD": "1",
        }
    else:
        extra_env = {
            "NVSHMEM_HCA_LIST": f"{devices[0]}:1",
            "FWD_DUP_DEV": devices[0],
            "FWD_FAIL_FIRST_PD": "1",
        }
    stats = _run_mlx5_case(mlx5_harness, extra_env=extra_env)
    assert stats["init_rc"] == 0
    assert stats["n_devices"] == 2
    assert stats["finalize_rc"] != 0
    assert stats["alloc_pd"] == 2
    assert stats["dealloc_pd_attempts"] == 2
    assert stats["dealloc_pd_ok"] == 1
    assert stats["close"] == stats["open"] - 1
    assert stats["failed_pd_ctx_close_attempts"] == 0
    assert stats["get_list"] >= 1
    assert stats["free_list"] == stats["get_list"]
    assert stats["ibv_loaded"] == 0
