# MuseSpark-open on VR (sm_107), TEP8 decode: env layers

Append to the gen (decode) role env, in this order:

| file | applies to | what |
|---|---|---|
| `decode_base_levers.env` | every TEP8 decode server | the 6 bitwise base lever settings the other layers assume (prep fold, packed prep append, overlap fold 2, hop input boundary, dist fabric + verify grid, drafter paged commit) |
| `decode_small_batch.env` | every TEP8 decode server | levers for batch sizes up to 16 (SWA 2-CTA, unpool direct wide, tile placement 33..128, o_proj L2 prefetch, 2-CTA hop producer, multi-request split-KV attention kernel + v2) |
| `decode_large_batch.env` | mbs > 16 | the 5 large-batch base keys (inert at <= 128 tokens) |
| `decode_wide256.env` | mbs > 16 (bs17..32) | the 129..256-row wide paths + multi-request split-KV attention kernel v2 |

All code these layers switch on is in this branch; no overlay is needed.
Every key not set by these four layers is expected to resolve to its lever auto default.
