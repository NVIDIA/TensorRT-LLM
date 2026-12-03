<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Examples for the Modeling V2 code rules

One section per layer of `tensorrt_llm/_torch/modeling_v2/CODE_RULES.md`. Each
section shows code that meets a rule and patterns that do not. The examples
illustrate the rules. Names, files and layouts in them are not requirements.
Paths are relative to `tensorrt_llm/_torch/modeling_v2/` unless they start with
`tests/`.

## Routing

Meets the rules:

- A refusal names the requirement that is not met. From
  `models/qwen4_exp/routing.py`:

  ```python
  raise NoTarget(
      f"speculative decoding {spec.spec_dec_mode.name}; the target runs one-model "
      "MTP-Eagle or no speculative decoding"
  )
  ```

- The suggested layout. In `models/qwen4_exp/routing.py`, `route` checks what the
  whole family shares, picks a ModelCore, and calls that ModelCore's own check
  before it returns the class.
- An accepted layout. All checks of every ModelCore of a family are in the
  family's `routing.py`.
- A clean-up moves a check from a ModelCore's constructor to routing. After the
  clean-up, a deployment that failed when the weights were loaded is declined
  with the reason, and under `auto` it runs on Modeling V1.

Does not meet the rules:

- Routing selects a ModelCore, and the ModelCore then fails an assertion in
  `post_load_weights` because an engine option has a value it does not support.
- A ModelCore cannot run its own MoE kernels for the deployment, falls back to
  the shared MoE implementation, and logs one line at INFO.

## ModelCore

Meets the rules:

- A switch that stays, with its comment. The comment says what the switch does,
  what its default is and why, and when turning it on has no effect:

  ```python
  #: Opt-in switch: <what turning it on does>. Off by default because <reason>.
  #: Read once, when the target is built; <where it has no effect>.
  EXAMPLE_ENV = "TRTLLM_MODELING_V2_EXAMPLE"
  ```

- A switch is read once, at import or in the constructor, and per-step code uses
  the value that was read.
- The first step sizes a buffer by the token count it sees, stores it, and no
  later step checks it again. This is an allowed exception.

Does not meet the rules:

- A table registers every switch with what turning it off restores and with its
  default, and says neither why the switch is kept nor when to turn it off.
- A registered switch guards code that can never run.
- A flag on the ModelCore is read by several methods and rewritten on every
  step.

## Target

Meets the rules. A sketch, not code from the repository:

```python
class DecodeTarget:
    def __init__(self, core):                   # core: the ModelCore, which owns the weights
        self.core = core

    def forward(self, x, md):                   # md: this step's attention metadata
        for layer in self.core.layers:          # the only branches come from the model structure
            x = rms_norm(x, layer.norm_w)
            x = attn_decode(x, layer.attn_w, md)
            x = moe_decode(x, layer.moe_w)
        return lm_head(x, self.core.head_w)
```

A `forward` can also call methods of the Target or functions of the ModelCore
that group the ops of one part of the model, as long as they call their ops in
execution order.

Branches in `forward` that meet the rules. Sketches again:

```python
if core.is_moe[i]:                         # model structure
    x = moe(x, layer.moe_w)
else:
    x = mlp(x, layer.mlp_w)

if inputs_embeds is None:                  # the step's input
    x = embed(input_ids, core.embed_w)

if num_tokens <= core.fused_max_tokens:    # one fused op, or the ops it replaces
    x, residual = fused_allreduce_norm(x, residual, layer.norm_w)
else:
    x = allreduce(x)
    x, residual = add_rms_norm(x, residual, layer.norm_w)
```

In the last branch the boundary was fixed at load, and both sequences are
written out in execution order. This is for judging a branch that exists. It
does not ask a clean-up to add one.

Does not meet the rules:

- `forward` picks between two ops that compute the same thing: they have the
  same inputs, outputs and reference, and differ in the kernel, such as a GEMM
  for few tokens and a GEMM for many tokens. Those two ops are one op. The
  choice is made inside it, at a boundary passed in from load.
- `forward` tests on every step whether a kernel or its handle exists.
- A mode flag is rewritten on every step and read by a dozen methods, so a
  change to decode can affect prefill.
- A Target whose `forward` only calls the `forward` of a model class. Which
  kernels the step runs has to be looked up in the model class.

## Op

Meets the rules. `catalog/activation/flashinfer_silu_and_mul.py` has all the
parts: `CELLS` with a reason per entry, `__call__` that calls one kernel, a
`reference` in plain PyTorch, and an `is_valid` that rejects a width the kernel
would fault on. Shortened:

```python
class FlashinferSiluAndMul(OpWrapper):
    CELLS = (
        Cell(why="decode-shaped, 2 x moe_intermediate (2048)",
             spec=dict(shape=(1, 4096), dtype=torch.bfloat16)),
        Cell(why="prefill-shaped: enough rows to cross the kernel's grid tiling",
             spec=dict(shape=(2048, 4096), dtype=torch.bfloat16)),
    )

    def __call__(self, x):
        return torch.ops.trtllm.flashinfer_silu_and_mul(x)

    def reference(self, x):
        gate, up = x.float().chunk(2, dim=-1)
        return (F.silu(gate) * up).to(x.dtype)
```

Does not meet the rules:

- An op class without `CELLS`.
- A `reference` that only raises, with no reference in the test either.
- A ModelCore that has kernels and defines no ops, so no kernel is compared with
  a reference on its own.
- An op that requires its caller to reorder the weights, does not check it, and
  computes a wrong result when the caller gets it wrong.

## Kernel

Meets the rules:

- A kernel that two ModelCores of a family use lives in the family's `kernels/`,
  and both ModelCores import it.
- A file that is identical in several ModelCores and keeps state of its own
  ModelCore in module-level variables: the logic moves to the family, and each
  ModelCore keeps a small file with only its state. Those small files are
  identical, and each says at the top which file it matches and why it is
  separate.
- A kernel copied from another family. Families cannot import each other, so
  each keeps its copy.

Does not meet the rules:

- A kernel file exists in three ModelCores with identical code and no comment. A
  bug fix reaches one of the three.
- C++/CUDA code of one model placed under `cpp/tensorrt_llm/kernels/`.

## Unit tests

Meets the rules. `tests/unittest/_torch/modeling_v2/activation/test_modeling_v2_flashinfer_silu_and_mul.py`
has two test functions: one runs every entry of `CELLS` against `reference`, the
other checks that the op refuses a width the kernel would fault on. Shortened:

```python
@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:40] for c in CELLS])
def test_certified_cells(cell) -> None:
    x = _build(cell.spec, ...)
    with validating(op):
        out = op(x)
    torch.testing.assert_close(out, op.reference(x))
```

Also accepted: a reference test that runs a sample of a long `CELLS` list, for
example the smallest, the median and the largest input of each dtype, to keep
test time down. This is for judging tests that already sample. It does not ask
a clean-up to reduce what a test runs.

Does not meet the rules:

- The same test file in the test directories of several ModelCores.
- A test that reads the source of a kernel and asserts on how it is written.

## Accuracy tests

Meets the rules:

- One test function loads the model once and runs several checks in that load,
  for example GSM8K, MMMU, the acceptance length and a long-context check, and
  reports every failure at the end.
- The acceptance-length threshold is registered with a comment that says how it
  was derived, for example the measured value minus a margin.

Does not meet the rules:

- Two test functions that use the same deployment and each load the model.
