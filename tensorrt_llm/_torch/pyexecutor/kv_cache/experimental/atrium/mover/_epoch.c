/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A process's export epoch word (docs/DEGRADE.md): one aligned 8-byte word of host memory the process owns, read by
 * other processes through their NIC or copy engine. atrium.mover.epoch builds this file with the system C compiler on
 * first use and calls it through ctypes.
 *
 * atrium_epoch_bump increments the word, then completes the store before it returns: whatever the process does next
 * (a release, a message, a kernel launch that rewrites the memory) cannot be observed before the new value by a device
 * reading the word. aarch64: `dsb sy` (a `dmb` orders accesses, it does not complete them); x86-64: `mfence`. The word
 * never wraps: at UINT64_MAX the bump is refused and the caller retires its exports instead.
 */
#include <stdint.h>

#if defined(__aarch64__)
#define ATRIUM_COMPLETE_STORES() __asm__ __volatile__("dsb sy" ::: "memory")
#elif defined(__x86_64__)
#define ATRIUM_COMPLETE_STORES() __asm__ __volatile__("mfence" ::: "memory")
#else
#error "atrium export epoch: no store-completion barrier for this architecture"
#endif

/* Increment *word by one, sequentially consistent and serialised with every other bump of it, and complete the store;
 * *out = the new value. 0, or -1 (unchanged) when the word is at UINT64_MAX. */
int atrium_epoch_bump(uint64_t *word, uint64_t *out) {
    uint64_t v = __atomic_load_n(word, __ATOMIC_SEQ_CST);
    do {
        if (v == UINT64_MAX)
            return -1;
    } while (!__atomic_compare_exchange_n(word, &v, v + 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
    ATRIUM_COMPLETE_STORES();
    *out = v + 1;
    return 0;
}

/* Set the word (its first value, before anything exports it), the store completed. */
void atrium_epoch_store(uint64_t *word, uint64_t value) {
    __atomic_store_n(word, value, __ATOMIC_SEQ_CST);
    ATRIUM_COMPLETE_STORES();
}

/* The word's value as this process last made it. */
uint64_t atrium_epoch_read(const uint64_t *word) {
    return __atomic_load_n(word, __ATOMIC_ACQUIRE);
}
