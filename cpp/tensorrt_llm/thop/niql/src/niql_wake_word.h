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
 */

/*
 * The wake group's node-tier publish: the one place its memory orders are written down.
 * niql_wake_group.c and tests/c/litmus_sb.c both include it, so the litmus pairs run this code.
 *
 * The contract (niql_remote.h, "Node words"): the publisher stores or adds the value, then loads
 * the waiter count, both seq_cst, and wakes only if the count is not 0. A waiter increments the
 * count, then loads the word, both seq_cst, and parks only on the value it loaded. Each side
 * stores, then loads the other's word: the store-buffering shape. Only seq_cst on both sides
 * forbids both loads from reading the old values, the outcome that loses a wake.
 */
#ifndef NIQL_WAKE_WORD_H_
#define NIQL_WAKE_WORD_H_

#include <stdatomic.h>
#include <stdint.h>

/* NIQLR_WAKE_WORD_SET(name, order) defines name(), the publish's atomic part with that memory
 * order: the library instantiates it seq_cst; the litmus test's control also instantiates it
 * relaxed, to show what the order prevents. It returns the waiter count it loaded (UINT32_MAX
 * without a count, which always wakes). */
#define NIQLR_WAKE_WORD_SET(name, order)                                              \
    static inline uint32_t name(                                                      \
        _Atomic uint32_t *word, _Atomic uint32_t *waiters, uint32_t value, int add) { \
        if (add) {                                                                    \
            atomic_fetch_add_explicit(word, value, order);                            \
        } else {                                                                      \
            atomic_store_explicit(word, value, order);                                \
        }                                                                             \
        return waiters ? atomic_load_explicit(waiters, order) : UINT32_MAX;           \
    }

NIQLR_WAKE_WORD_SET(niqlr_wake_word_set, memory_order_seq_cst)

#endif /* NIQL_WAKE_WORD_H_ */
