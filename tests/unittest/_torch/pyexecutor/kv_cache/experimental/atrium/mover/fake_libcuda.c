/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A stand-in for libcuda.so.1 (built with that soname) for the native helper's tests without a GPU
 * (tests/mover/test_pacer_native.py): the driver entry points atrium/mover/_pacer.c looks up, on host memory. Copies
 * are memcpy; the gather "kernel" does the kernel's work here, from the arguments _pacer.c passes it.
 * fake_fail_after(k): every copy after the first k fails (CUresult 700); fake_batched(0): the batched copy refuses.
 */
#include <stddef.h>
#include <string.h>

typedef unsigned long long D;
static int fail_after = -1, copies = 0, batched = 1, batches = 0;

void fake_fail_after(int k) { fail_after = k; copies = 0; }
void fake_batched(int on) { batched = on; batches = 0; }
int fake_batches(void) { return batches; }

static int copy(D d, D s, size_t n)
{
    if (fail_after >= 0 && copies >= fail_after)
        return 700; /* CUDA_ERROR_ILLEGAL_ADDRESS */
    ++copies;
    memcpy((void *)(size_t)d, (const void *)(size_t)s, n);
    return 0;
}

int cuCtxGetCurrent(void **c) { *c = (void *)1; return 0; }
int cuEventCreate(void **e, unsigned f) { (void)f; *e = (void *)1; return 0; }
int cuEventRecord(void *e, void *s) { (void)e; (void)s; return 0; }
int cuEventSynchronize(void *e) { (void)e; return 0; }
int cuEventDestroy_v2(void *e) { (void)e; return 0; }
int cuMemcpyAsync(D d, D s, size_t n, void *st) { (void)st; return copy(d, s, n); }
int cuMemcpyBatchAsync_v2(D *d, D *s, size_t *n, size_t count, void *attrs, size_t *idx, size_t nattrs, void *st)
{
    size_t i;
    int r;
    (void)attrs; (void)idx; (void)nattrs; (void)st;
    if (!batched)
        return 1; /* CUDA_ERROR_INVALID_VALUE: the caller copies range by range */
    ++batches;
    for (i = 0; i < count; ++i)
        if ((r = copy(d[i], s[i], n[i])) != 0)
            return r;
    return 0;
}
int cuMemcpyDtoHAsync_v2(void *d, D s, size_t n, void *st) { (void)st; return copy((D)(size_t)d, s, n); }
int cuMemcpyHtoDAsync_v2(D d, const void *s, size_t n, void *st) { (void)st; return copy(d, (D)(size_t)s, n); }

/* the gather kernel's work: args = {&tab, &pages, &npools, &npages, &stage, &rec} */
int cuLaunchKernel(void *fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                   unsigned shm, void *st, void **args, void **extra)
{
    const D *tab = (const D *)(size_t)*(D *)args[0];
    const long long *pages = (const long long *)(size_t)*(D *)args[1];
    int npools = *(int *)args[2], p;
    long long npages = *(long long *)args[3], j;
    unsigned char *stage = (unsigned char *)(size_t)*(D *)args[4];
    D rec = *(D *)args[5];
    (void)fn; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)shm; (void)st; (void)extra;
    for (j = 0; j < npages; ++j)
        for (p = 0; p < npools; ++p) {
            D step = tab[2 * npools + p];
            memcpy(stage + j * rec + tab[npools + p], (const void *)(size_t)(tab[p] + (D)pages[j] * step), step);
        }
    return 0;
}
