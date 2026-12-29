(device-copy-plan)=

# Per-Step Device Copies: the Copy Plan

Between two decode CUDA graph replays, the next step's inputs and metadata reach their graph-stable device buffers as
a chain of small copies (position ids, KV lengths, page tables, the graph runner's static inputs, speculative RNG
seeds). Each one is a separate operation on the stream that the next graph waits for, so the GPU idles for the whole
chain. The copy plan in `tensorrt_llm/_torch/pyexecutor/device_copy.py` is the runtime's mechanism for these copies.
New runtime code that issues per-step copies uses it.

## The mechanism

Two questions decide what happens to a per-step copy, and two different owners answer them.

* **When the copy must land** is decided by the model, because it depends on who reads the destination. Every copy in
  shared runtime code names its call site with a `CopySite` and goes through `device_copy.copy` (or
  `device_copy.fill_tail`). A model declares a `CopyPlan` as `copy_plan` on the model:
  * `merge`: the sites whose copies are staged into the step's pack. The pack is issued as one upload and one scatter
    launch, at the latest when the graph replays.
  * `flush_after`: barrier sites, whose staged copy must land before anything that runs next. Shared code with an eager
    reader calls `device_copy.barrier()` when `device_copy.merges_now()` holds for the sites it reads. `merges_now()` is
    an eligibility hint, because a copy still runs eagerly when the pack cannot stage it.
  * `parallel_scatter`, `changed_span` and `final_flush=InGraph(...)`: how the pack is issued. `InGraph` makes the
    replayed graph's own prologue issue it.
* **Whether the copy is needed at all** is decided by the buffer owner, because it depends on the values and on who
  else writes the buffer. The owner passes `unchanged=True` when the destination already holds the values, or keeps a
  `device_copy.DeviceCopyBuffer` with the copy's site as its record of what the buffer holds.
  For an H2D site, `update()` uploads changed values eagerly unless the active plan merges the site.
  During CUDA graph capture, `update()` always issues the copy and clears the record because the copy runs on
  every replay. Owners that issue their own copies use `site=None` and track them with `matches()`, `record()`
  and `invalidate()`.

`TLLM_DEVICE_COPY_CHECK=1` verifies at runtime what a plan and its owners assert:
* that nothing writes a merged destination before its flush;
* that every skipped (`unchanged`) copy really holds its values.

The unit tests run with this check on (`tests/unittest/conftest.py`).

## Adopting the copy plan in a model

1. Name the model's own copy sites in a `CopySiteEnum` of its own, next to the code that issues them. Shared sites are
   in `device_copy.CopySite`.
2. Build the plan from the readers of each destination:
   * merge what no device work touches before the graph replay;
   * anchor a `flush_after` barrier on each copy that an eager reader consumes;
   * set the plan as the model's `copy_plan`.
3. Let each buffer owner skip its unchanged uploads on its own, with a `DeviceCopyBuffer` that has the copy's site.
4. Test the model with `TLLM_DEVICE_COPY_CHECK=1`. Compare its step time with the same workload before the change.

## MiniMax and Qwen

MiniMax-M3 and M3.1 declare their plans with `msa_copy_plan`. The attention backends share the `MsaCopySite` enum.
A model can use the native serial scatter for eager segments and a custom prologue for graph replay.
Without a custom prologue, a native-only target flushes before replay.

An engine that requests `private_metadata_buffers` owns the metadata pool and the upload records for its graph keys.
MiniMax can skip unchanged page tables and speculative slot and control uploads because only the host writes them.
A device kernel can change the sequence lengths and cache slots. Always refresh those buffers.
An eager subpage expansion reads the block table before replay, so it needs a barrier.

Qwen uses `RuntimeHooks.stage_mtp_rng` to include Philox state in steady MTP staging.
On other steps, the four `SPEC_RNG_*` uploads follow the active plan or run eagerly.
