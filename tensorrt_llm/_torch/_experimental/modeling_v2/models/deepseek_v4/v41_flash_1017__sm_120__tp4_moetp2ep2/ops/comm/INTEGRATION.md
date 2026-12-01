<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Decode IPC collectives: integration

These are the decode-size TP combines of the cz-inference-engine DeepSeek-V4.1 recipe (engine main 04989526), ported
as CUDA-IPC kernels on PCIe P2P. Each call is one kernel, and every call is graph-capturable. Nothing here is wired
in yet. This file says where each piece goes.

| File | What |
|---|---|
| `csrc/ipcProto.cuh` | The flag protocol: uint32 epoch flags, `st.release.sys` / `ld.acquire.sys`, wraparound-safe compare, parity double buffer, per-block epochs in device memory (graph replay needs no reset), bounded spin with printf + `__trap`, a PDL entry hook and the launch helper. czie had two copies (`ipc_proto.cuh` and the one inside `ipc_ar.cu`); both kernels now use this one header. |
| `csrc/ipcComm.h` | Host API: workspaces, slab and IPC handle helpers, the `invoke*` launchers. |
| `csrc/ipcCommF32.cu` | `ipc_ar.cu` modes 0-2: the FP32 all-reduce ("ipc_small"). Grid 64 x 128. One-shot flat at rows < 4, two-shot flat at 4 <= rows < 24, two-shot staggered at rows >= 24. The host-staged modes 3-8 are not ported. |
| `csrc/ipcCommBf16.cu` | `ipc_bf16.cu`: BF16 wire with an FP32 rank-order sum. Mode 0 (one-shot, rows < 8) and mode 1 (two-shot with one destination per CTA, rows >= 8). Also `sum_bf16_add` (P2 form ii), the mode-3 byte all-gather, the one-owner sum (mode 0/1 on a BF16 input), and `sum_bf16_pr` (the idea-695 pair-reduce fold). Grid (W-1) x 16 x 128, which is 48 x 128 at TP4. Mode 2 (staggered) was never served and is not ported. |
| `csrc/ipcCommOp.cpp` | Torch bindings: the `ipc_comm_*` setup ops (catch-all) and the four CUDA data ops. |
| `ops/comm/ipc.py` | Init, route agreement, the serving rule, and the entry points. |
| `ops/comm/fakes.py` | Fakes for the four data ops. |
| `tests/unittest/_torch/modeling_v2/models/deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/test_modeling_v2_dsv41_flash_ipc_comm.py` | Multi-GPU test on 2 and 4 GPUs. It is skipped without SM120 GPUs, peer access or the built library. |

## Build

* The three sources (`ipcCommF32.cu`, `ipcCommBf16.cu`, `ipcCommOp.cpp`) match the target's existing
  `SOURCES *.cu *.cpp` glob. The two headers are included as
  `"deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/..."`. **No CMake change is needed.**
* **Compile flags: none to add.** Do **not** add these files to the `--use_fast_math` list in
  `models/deepseek_v4/csrc/CMakeLists.txt`. Its flush-to-zero would change FP32 sums that involve denormals, and the
  bitwise claims below would no longer hold. The default `-O3` and `ARCHS 120f` are fine. The PTX needs sm_90 or
  newer (`griddepcontrol`) plus `ld.acquire.sys`, `st.release.sys` and `%globaltimer`.
* No DEPS beyond cudart (`cudaMalloc`, `cudaIpc*`, `cudaLaunchKernelEx`), which the family library already links.
* Local checks: `py_compile` passes on all the new `.py` files. Both `.cu` files pass a clang CUDA `-fsyntax-only`
  check, host and device side, against stub headers. Nothing has been compiled with nvcc or run.

## Fakes

Once the library carries the ops, add this line to `fake_ops.py`:

```python
from .ops.comm import fakes as _ipc_comm_fakes  # noqa: F401  (IPC collective data ops)
```

The loader fails a fake whose op the library does not define, so add the line in the same change that builds
`csrc/ipcComm*`. `ops/comm/__init__.py` imports nothing on purpose. `fake_ops.py` runs before `native.native_ops`
exists, and `ipc.py` imports `native_ops`.

## Init (collective, before warmup / capture / KV budget)

`ModelLoader.load` (`pyexecutor/model_loader.py:1992`) calls every module's `post_load_weights()` while the engine
is built. That happens before `warmup`, before the KV-cache capacity step (`py_executor_creator.py:1322`) and
before graph capture. The calls run on every rank in the same module order. Append the init to
`DeepseekV41ForCausalLM.post_load_weights` (`modeling.py:2642`):

```python
    def post_load_weights(self):
        super().post_load_weights()
        ...  # existing body
        # Decode IPC collectives (ops/comm): one FP32 and one BF16-wire slab per rank (~8-10 MiB each at
        # 128 x 4096), opened by every TP peer. Collective; idempotent (weight reloads call this again).
        from .ops.comm.ipc import init_ipc_collectives

        mapping = self.model_config.mapping
        if mapping.tp_size > 1 and not mapping.enable_attention_dp and torch.cuda.is_available():
            self._ipc_route = init_ipc_collectives(mapping, hidden=self.config.hidden_size)
```

`init_ipc_collectives(mapping, hidden=..., max_rows=128)` does the following:

1. Checks P2P with `tensorrt_llm._ipc_utils.can_access_peer`, then agrees the answer on every rank.
2. On each rank, `cudaMalloc` + memset + device sync for each slab.
3. Exchanges the `cudaIpcGetMemHandle` handles through `Distributed.get(mapping).tp_allgather`. This is the path
   `IpcMemory.open_ipc_memory` uses.
4. Opens the peers' slabs with `cudaIpcOpenMemHandle(cudaIpcMemLazyEnablePeerAccess)`. Any failure on any rank
   turns the route off on all ranks.
5. Registers the workspaces, synchronizes and runs a TP barrier.
6. All-gathers the route dict and **raises if any rank differs**.
7. Preloads every kernel instantiation (`cudaFuncGetAttributes`), so lazy module loading never happens during capture.
8. Runs a collective eager self-check: one call per path with exactly representable inputs. It raises on every rank
   if any rank is wrong.

It returns `{"route": "ipc", ...}`, or `{"route": "off", "reason": ...}` for tp 1, multi-node, attention DP, no P2P,
or a world size outside {2, 4, 8}. When the route is off, every entry returns None.

## The serving rule: `note_forward()` at the top of the model forward

Entries serve only on the **decode forward's stream while a CUDA graph captures**. Add this as the first statement
of `DeepseekV41ForCausalLM.forward` (`modeling.py:2824`), or of `DeepseekV41Model.forward` (`modeling.py:1057`), on
every rank:

```python
        from .ops.comm.ipc import note_forward

        note_forward()  # records the capture stream of a decode-graph forward; any other forward clears it
```

The following always get None and keep the existing collective:

* the eager warmup run before each capture;
* eager prefill and mixed steps;
* every side stream (`MoeShared`, `MhcCoeffs`, `MlaCompressor`, the comm stream of the AR pipeline);
* graphs captured on another stream, such as `tail_moe_graph`.

`ipc_eager()` (a context manager) also admits eager calls on the current stream. Tests use it. An eager decode
twin could use it too, but only if every rank enters it around the same calls.

## Entry points (gate-and-fallback: `None` means run the existing path)

| Entry | Input | Output and numerics |
|---|---|---|
| `ipc_combine(y, "attn")` | wo_b partial, BF16 (or BF16-valued FP32), 2-D, rows <= 128 | BF16 `bf16_rn(((y0+y1)+y2)+y3)`, FP32 adds in rank order. **Bitwise `bf16(ipc_combine(y.float(), "f32"))`**, identical on every rank. |
| `ipc_combine(y, "f32")` | FP32 partial | FP32 rank-order sum (ipc_small): a reordered class vs NCCL's ring. |
| `ipc_combine(y, "moe", add=None)` | FP32 MoE partial (routed + this rank's shared slice) | BF16. At `MOE_BF16_BAND` = 4..128 rows: RNE-BF16 of each rank's y, FP32 rank-order sum, one RNE (idea 599, **precision class**, rel_l2 ~2.7e-3). Below 4 rows: the FP32 sum and one RNE. `add` is a BF16 replicated addend (e.g. the shared expert) added in FP32 before the RNE (P2 form ii). |
| `ipc_combine(y, "moe")` | BF16 partial | BF16 wire at every row count: bitwise `bf16(rank-order FP32 sum of the BF16 partials)`. |
| `ipc_all_gather_rows(x, batch)` | any dtype, bytes % 16 == 0 | `allgather(x, dim=0)` in rank order, a byte copy (exact). Band 4..128 on `batch`. |
| `ipc_one_owner_sum(x, batch)` | BF16 with at most one nonzero owner per element | `all_reduce(x)` exactly (x_owner, +0 for -0). Band 4..128. |
| `ipc_moe_pair_combine(c, pos, ktop, rows, pre)` | persist MoE pair rows | Bitwise `ipc_combine(pair_reduce(c, pos) [+ pre], "moe")`. Band 8..8 (idea 695 S0). |
| `ipc_combine_ready(kind, rows)` | none (host check) | Tells you before the GEMM whether a site may skip its fused all-reduce. |

Every data entry also takes `pdl=False, trigger_early=False`. With `pdl=True` the kernel launches with the
programmatic-serialization attribute and waits for its predecessor in `griddepcontrol.wait`. With
`trigger_early=True` the kernel also releases its PDL dependents right after that wait; this is the IPC analogue of
`AllReduceParams(trigger_completion_at_end=False)`. The kernel always executes `griddepcontrol.wait` first, which
is a no-op without the attribute, so another IPC call can never read an epoch early. Both default to off (czie's
launches). With `TRTLLM_ENABLE_PDL=0` the attribute is never set.

## Call site 1: attention `o_b_proj` (wo_b) all-reduce

Today two paths reduce the wo_b partial in BF16 with `o_b_proj.all_reduce`:

* `attention/lowm_wo.py:166-172` for decode M <= 8:

  ```python
          if self._use_direct_wo_b():
              result = self._wo_b_mm(o_lora)
              if self.o_b_proj.reduce_output:
                  result = self.o_b_proj.all_reduce(
                      result, all_reduce_params=_attn_all_reduce_params(output.shape[0])
                  )
  ```

* `Linear.forward` inside `self.o_b_proj(...)` for every other row count
  (`attention/sparse_output.py:67`, `attention/csa2_module.py:657/706`).

The one site that covers both is the decoder layer. It already toggles `o_b.reduce_output` for the prefill AR
pipeline. In `DeepseekV41DecoderLayer.forward` (`modeling.py:872-879`), the existing code is:

```python
        else:
            x_attn = self.self_attn(
                position_ids=position_ids,
                hidden_states=layer_input,
                attn_metadata=attn_metadata,
                all_reduce_params=AllReduceParams(enable_allreduce=not self.disable_attn_allreduce),
                **kwargs,
            )
```

Replace it with:

```python
        elif (
            not self.disable_attn_allreduce
            and o_b.reduce_output
            and o_b.all_reduce is not None
            and not getattr(o_b, "use_fused_gemm_allreduce", False)
            and ipc_combine_ready("attn", layer_input.shape[0])
        ):
            # Decode graph: o_b_proj returns its BF16 partial; the IPC BF16-wire combine sums it
            # (bitwise bf16 of the FP32 rank-order sum). Same toggle as the prefill AR pipeline above.
            o_b.reduce_output = False
            try:
                x_attn = self.self_attn(
                    position_ids=position_ids,
                    hidden_states=layer_input,
                    attn_metadata=attn_metadata,
                    all_reduce_params=AllReduceParams(enable_allreduce=False),
                    **kwargs,
                )
            finally:
                o_b.reduce_output = True
            reduced = ipc_combine(x_attn, "attn")
            x_attn = reduced if reduced is not None else o_b.all_reduce(x_attn)
        else:
            x_attn = self.self_attn(  # unchanged
                ...
            )
```

Add `from .ops.comm.ipc import ipc_combine, ipc_combine_ready` to the imports of `modeling.py`.

Notes:

* With `reduce_output=False`, `lowm_wo` takes its direct GEMM path (`_use_direct_wo_b` checks `reduce_output`
  first), so the M <= 8 low-M wo_b kernel still runs.
* To keep the M <= 4 early trigger (idea 313: the K1-fold router stages its weights while the all-reduce polls),
  pass `pdl=True, trigger_early=layer_input.shape[0] <= 4`. That is an A/B for the lead. czie served it without PDL.
* If you would rather touch only `lowm_wo.py` (M <= 8), replace its `self.o_b_proj.all_reduce(result, ...)` call
  with `ipc_combine(result, "attn")` and fall back to the existing call when it returns None. Row counts 9..128
  then stay on the TRT-LLM all-reduce.

## Call site 2: MoE output all-reduce

`DeepseekV4MoE.forward` (`_v4.py:2568-2574`), existing code:

```python
                assert shared_output.size() == routed_output.size(), "unmatched tensor shape"
                final_hidden_states = shared_output + routed_output

            if not self.use_dp and self.mapping.tp_size > 1:
                final_hidden_states = self.allreduce(
                    final_hidden_states, all_reduce_params=final_all_reduce_params
                )
```

Replace the all-reduce with:

```python
            if not self.use_dp and self.mapping.tp_size > 1:
                reduced = None
                p = final_all_reduce_params
                if p is None or (p.enable_allreduce and p.fusion_op == AllReduceFusionOp.NONE):
                    reduced = ipc_combine(final_hidden_states, "moe")
                if reduced is not None:
                    final_hidden_states = reduced
                elif p is None or p.enable_allreduce:
                    final_hidden_states = self.allreduce(final_hidden_states, all_reduce_params=p)
```

Notes:

* The `p.enable_allreduce` check keeps the `elif` from bypassing `AllReduce`'s own no-op for a deferred all-reduce
  (`defer_final_allreduce`, the prefill AR pipeline): it returns its input unchanged then, exactly as today.
* Import `ipc_combine` from `.ops.comm.ipc` (`AllReduceFusionOp` is already imported in `_v4.py`).
* Optionally pass `pdl=True, trigger_early=not p.trigger_completion_at_end`. This matches
  `_moe_ar_trigger_at_end`: early trigger at M <= 8.
* **Numerics depend on the MoE / shared-expert ports.** Today `routed_output` and `shared_output` are BF16 and are
  summed in BF16, so `ipc_combine(..., "moe")` serves the BF16 wire. The result is bitwise
  `bf16(rank-order FP32 sum of the BF16 partials)`: already fixed-order, but it carries the extra BF16 rounding
  of `shared + routed`. To get czie's numerics, the ports must hand over **FP32 partials**:
  * **P1** (the tpsh sites; TRT-LLM's decode shared split, where this rank's shared column slice is joined
    **before** the combine): `y = routed_f32 + shared_part_f32` (one FP32 add), then `ipc_combine(y, "moe")`.
    That gives the BF16 wire at 4..128 rows (precision class) and below 4 rows the FP32 sum with one RNE. The
    consumer takes the BF16 result as is (czie PROLOGUE 0).
  * **P2 form i** (bucket 128, replicated shared expert joined **after** the combine, keeping its stream overlap;
    czie's served form): `yb = ipc_combine(routed_f32, "moe")`, join the shared stream, then the consumer computes
    `RNE(f32(yb) + f32(sh))` (czie PROLOGUE 2, two roundings).
  * **P2 form ii** (unserved in czie: +0.51 ms in situ because the early join serializes the shared expert):
    `ipc_combine(routed_f32, "moe", add=sh)`.
* **Interface with the mHC boundary port** (`ops/mhc/czie_boundary.py`, see `ops/mhc/INTEGRATION_CZIE.md`
  "Interfaces to other ports"). Feed a BF16 result of `ipc_combine(..., "moe" | "attn")` as `x_prev` with
  `prologue=0`. Below the MoE band (rows < 4), czie fed the FP32 sum to PROLOGUE 1. You can do the same by calling
  `ipc_combine(y_f32, "f32")` and passing the FP32 result with `prologue=1`, which saves the separate cast launch
  that `"moe"` makes there. The bits are the same.
* The `tail_moe_graph` 128-row replay window is captured outside the noted stream, so it keeps the TRT-LLM
  all-reduce. To serve it, call `note_forward()` inside that capture. Every rank must capture it identically.
* **Pair-reduce fold (idea 695, served at 8 rows only).** This applies only once the persist MoE port defers its
  pair reduce and exposes czie's `(c [P, D], pos int32 [T * ktop], ktop)`. Call
  `ipc_moe_pair_combine(c, pos, ktop, T, pre=shared_part_f32 or None)` in place of
  `ipc_combine(pair_reduce(c, pos) + pre, "moe")`. The result is the same bits, with one launch fewer per site.

## Other czie sites

| czie site | TRT-LLM target | Use |
|---|---|---|
| vocab-parallel embed one-owner sum (`model.embed_hc`) | N/A: `embed_tokens` is replicated (no TP all-reduce). | Not applicable. |
| indexer row-parallel top-k all-gather (`model.indexer_decode`, int64) | N/A: the CSA2 indexer has no row-parallel all-gather. | Not applicable. |
| greedy head (value, index) all-gather | N/A: the sampler's TP argmax uses `distributed/ll_exchange.py` TPKeyExchange. | Not applicable. |
| (new, not a czie site) Engram row-shard combine, `modeling.py:416-419` `self.embed_all_reduce(...)` (zero-masked row shards: one owner per element) | `ipc_one_owner_sum(embeddings, batch=T)` when the embeddings are BF16 [T, H*D], else the existing all-reduce | Exact. Not measured on this target; band 4..128 as czie's small sites. |
| (new) Engram WKV N-shard all-gather, `modeling.py:401` `allgather(local, self.mapping, dim=0)` (T <= 4) | `ipc_all_gather_rows(local, batch=T)`, which returns the same rank-major [tp*T, rows] | Exact. Only T = 4 falls in the band. |

## Not ported (so nothing in this target depends on them)

* **Host-staged MODE 3-8** (`DSV41_IPC_TRANSPORT=host`, pinned POSIX shm) and **agsum / wob128**. These serve
  fabrics without GPU P2P; this target is P2P-only.
* **Eager split combines** (`combine.py`). For wo_b at T >= 256: a BF16 all-to-all, an FP32 rank-order sum (Triton
  `sum_parts`), then a BF16 all-gather. For the MoE at T >= 512, `a2a_bf16` (branch 103, precision class): a BF16
  all-to-all of row shards, the shared expert on this rank's rows, an FP32 rank-order sum + shared, one cast, then
  a BF16 all-gather. They need a TP all-to-all on a process group, and `tensorrt_llm/_torch/distributed/ops.py`
  has `allgather` / `reducescatter` but no TP all-to-all wrapper. The MoE one also has to be built into the
  MoE/shared-expert port, because it runs the shared expert on this rank's rows only. The eager prefill path
  already has its own AR pipeline (`ops/mhc/ar_pipeline.py`). Lower priority. Port them together with the prefill
  MoE.
* czie's diagnostics: the `ipc_bf16` mode 2, `sum_bf16_pr_dry`, `DSV41_IPC_AR_COUNT`, and the per-route env knobs.
  The target has no env vars: bands and grids are the module constants in `ipc.py`, at czie's served values.

## NCCL fabric settings of the czie run (document only: process environment, not target code)

These are from `backbone/distributed.py:97-120` and `240-264`, set before `init_process_group`. An operator's
explicit value wins.

* `NCCL_P2P_LEVEL=SYS`: cross-switch ring hops use GPU P2P instead of SHM staging. Same ring, bit-identical.
* `NCCL_MIN_P2P_NCHANNELS=8` and `NCCL_MAX_P2P_NCHANNELS=8`: the SendRecv channels of the prefill all-to-alls
  (14-16% faster BF16 A2A at T >= 1024). A byte copy.
* Fabric components that served runs could add: `ch4` (`NCCL_MIN_NCHANNELS=4`, `NCCL_MAX_NCHANNELS=4`), which pins
  the 4 ring channels NCCL picks under P2P; `ring` (`NCCL_ALGO=Ring`); `shmgraph`
  (`NCCL_GRAPH_FILE=backbone/nccl_graph_ring4.xml`, ring 0-1-2-3, speedintra 20). With these, every eager AR / RS
  row is bitwise the shm+ch4 result while data still moves over P2P.

## Risks and invariants

* **Same call sequence on every rank, per workspace.** Epochs are per-block counters that every rank advances
  identically. A call issued on one rank and not another, or with another row count (hence another mode), leaves
  the peers spinning. After 60 s (FP32) or 30 s (BF16) the kernel prints `ipc_proto TIMEOUT: kernel K rank r: no
  flag from rank p ...` and traps (a CUDA error, not a silent hang). TP ranks capture and replay the same graphs
  in the same order, which keeps this true. Watch any rank-dependent branch around a call site. Attention DP
  (ranks with different row counts) is refused at init.
* **Capture stream only.** Two IPC calls on different streams could run concurrently and race a block's epoch.
  `note_forward()` plus the stream check enforce this. Never call the raw `*_raw` functions in model code.
* **Graph lifetime.** Captured kernels bake in slab and counter pointers. Call `close_ipc_collectives()`
  (collective) only after every graph that used them is destroyed. At process exit you can skip it.
* **Memory.** Two slabs of about 8 MiB each at 128 x 4096 (FP32 `2 * 128 * hidden * 4 B` + flags; BF16
  `2 * W * 128 * hidden / 8 * 16 B` + 28 KiB of flags), plus small counters per rank. They are allocated in
  `post_load_weights`, before the KV budget.
* **Precision.** `"attn"` and `"f32"` are exact or reordered classes. `"moe"` on FP32 partials at 4..128 rows is
  the czie precision exception (idea 599). Accuracy sign-off is the run's GSM8K procedure.
* **Coexistence.** The existing `AllReduce` (lamport IPC buffers, NCCL, LOWPRECISION) stays in use for eager steps
  and every fallback. The IPC slabs are separate allocations.
* **PDL.** Off by default. If enabled, the predecessor and successor must follow the `griddepcontrol` contract. All
  target kernels launched with `pdl=True` already do.

## Tests

```bash
pytest tests/unittest/_torch/modeling_v2/models/deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/test_modeling_v2_dsv41_flash_ipc_comm.py -v
```

The suite is 6 cases: world {2, 4} x {eager, graph, gates_and_wraparound}. Each case spawns one process per rank
with an NCCL group. It needs SM120 GPUs with peer access and the built target library.

* **eager**: FP32, all modes and in place, at rows 1..128. Bitwise vs the rank-order sum of `dist.all_gather`, and
  close to `dist.all_reduce`.
* **eager**: BF16 wire, modes 0/1, BF16 and FP32 inputs. Bitwise. Also the wo_b claim, the MoE class
  (rel_l2 < 1e-2 vs NCCL) and `+ add`.
* **eager**: the byte all-gather vs `all_gather_into_tensor` and the one-owner sum vs `all_reduce`, both bitwise.
* **eager**: the pair fold (FP32 / BF16 c, with and without pre, modes 0/1) vs the BF16 wire of the PyTorch pair
  reduce, bitwise.
* **graph**: three graphs (2, 8 and 32 rows) captured with `note_forward()`, then replayed interleaved with fresh
  inputs and checked bitwise. A side stream inside the capture gets None, and an eager call gets None.
* **gates_and_wraparound**: the serving gates, then calls across the 2^32 epoch wraparound (`seed_epoch`).
