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
"""A request's reuse identity besides its token ids, as the rank's chain keys take it (``protocol.chain_keys``'s
``salt``): its reuse scope (LoRA id, cache salt) and the engine's extra keys, the multimodal items its prompt holds.

The engine keys its own blocks over the prompt with each multimodal placeholder token replaced by an identity of its
item's content hash and its position in the item (KVCacheManagerV2 ``_augment_tokens_for_block_reuse``). The same
facts go into atrium's keys as spans (``protocol.Reuse``): a prompt whose placeholder tokens are equal but whose images
differ parts from another at the first block an image touches. A text-only request keeps the plain salt (bytes or
None), so its keys are what they were. Imports nothing from tensorrt_llm or torch.
"""

from typing import Optional

import numpy as np

from ...service import protocol as P


def scope_salt(lora, cache_salt) -> Optional[bytes]:
    """The reuse scope as a salt: the LoRA task id and the cache salt (None: neither)."""
    parts = [b"lora:%d" % int(lora)] if lora is not None else []
    parts += [b"salt:" + str(cache_salt).encode()] if cache_salt else []
    return b"|".join(parts) or None


def digest(hash_ints) -> bytes:
    """An item's content hash (the engine's 8 x int32 multimodal hash, or bytes) as bytes."""
    if isinstance(hash_ints, (bytes, bytearray)):
        return bytes(hash_ints)
    return b"".join(int(v).to_bytes(4, "big", signed=True) for v in np.asarray(hash_ints, np.int64).tolist())


def _ints(x):
    return None if x is None else np.asarray(x, np.int64).reshape(-1).tolist()


def mm_spans(src) -> tuple:
    """The multimodal spans of a request (``protocol.Reuse.extra``), from an object with the engine's multimodal fields
    (``multimodal_hashes`` with ``multimodal_positions`` / ``_lengths``, one contiguous span per item; or the run
    layout ``multimodal_item_run_cu_offsets`` / ``_run_positions`` / ``_run_lengths``, an item split by text, which
    wins). () when it has no multimodal item, or hashes without positions: the engine keys those blocks by their
    token ids too."""
    hashes = getattr(src, "multimodal_hashes", None)
    if hashes is None or len(hashes) == 0:
        return ()
    dg = [digest(h) for h in hashes]
    cu, rpos, rlen = (_ints(getattr(src, f, None)) for f in ("multimodal_item_run_cu_offsets",
                                                              "multimodal_run_positions", "multimodal_run_lengths"))
    if cu is not None and rpos is not None and rlen is not None:
        out = []
        for item in range(len(cu) - 1):
            off = 0
            for r in range(cu[item], cu[item + 1]):
                out.append((rpos[r], rlen[r], dg[item], off))
                off += rlen[r]
        return tuple(out)
    pos, ln = _ints(getattr(src, "multimodal_positions", None)), _ints(getattr(src, "multimodal_lengths", None))
    if pos is None or ln is None:
        return ()
    return tuple((p, n, d, 0) for p, n, d in zip(pos, ln, dg))


def identity(salt: Optional[bytes], spans: tuple):
    """What the rank's chain keys take: the plain salt for a text-only request, else a ``protocol.Reuse``."""
    return P.Reuse(salt, spans) if spans else salt


def of_request(req):
    """The identity of an engine request (``LlmRequest``) at activation."""
    return identity(scope_salt(getattr(req, "lora_task_id", None), getattr(req, "cache_salt", None)), mm_spans(req))


def of_enqueued(req, lora, cache_salt):
    """The identity of an executor request (``tllm_executor.Request``) at enqueue: its multimodal fields are on its
    ``multimodal_input``."""
    return identity(scope_salt(lora, cache_salt), mm_spans(getattr(req, "multimodal_input", None)))
