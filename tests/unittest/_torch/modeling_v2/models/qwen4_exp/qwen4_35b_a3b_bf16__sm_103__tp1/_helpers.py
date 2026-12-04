# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers for the target's whole-model GPU tests on a cut of the Qwen4-35B-A3B BF16 checkpoint.

**The cut checkpoint** (`write_cut_checkpoint`) is the checkpoint at four decoder layers -- layers
0-2 Gated DeltaNet with the PLE block on layer 1, layer 3 full attention -- with everything the
stack holds outside its layers: the embedding, the stack-final hyper-connection mixer, lm_head, the
whole vision tower and the MTP module (`mtp.*`, which reads the end of the stack whatever its
depth). Its config differs from the checkpoint's in three text fields: `num_hidden_layers` (4),
`layer_types` (the first four) and `ngram_vocab_size_base`.

The PLE n-gram table is 128 shards of 1,250,028 rows (41 GB): too big to copy. The cut config
shrinks `ngram_vocab_size_base`, which sizes the hash's per-head id spaces (the primes from the
base on) and so the table (their sum, padded to `make_ngram_vocab_size_divisible_by`). The cut
writes the table's leading rows at that height, in `split_ngram_parts` equal shards, and the
per-head vocabulary sizes and offsets the built-in implementation derives from the cut config; the
layer multipliers (which the base does not enter) stay as stored. Every other tensor is the
checkpoint's, bit for bit, and the tokenizer, processor and remote-code files are symlinks to the
checkpoint's.

**The runs** (`run_llm`) are one in-process LLM-API engine each, at the gates' options, returning
each request's context and generation logits.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import hashlib
import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
from utils.llm_data import llm_models_root

from .test_routing import _CHECKPOINT as CHECKPOINT
from .test_routing import _CORE as GATE_OPTIONS

#: Decoder layers the cut keeps: GDN 0-2 (PLE on 1) and the first full-attention layer, 3.
CUT_LAYERS = 4
#: The cut's `ngram_vocab_size_base`: 16 heads of ~50k ids, an 801,280-row table (205 MB).
CUT_NGRAM_VOCAB_SIZE_BASE = 50_000
#: Bumped whenever what `write_cut_checkpoint` writes changes, so a cached cut is rebuilt.
_CUT_FORMAT = 2
_STAMP = "cut.json"

_LM = "model.language_model"
_LAYER_KEY = re.compile(rf"^{re.escape(_LM)}\.layers\.(\d+)\.")
#: Bytes a cut safetensors file holds before the next one starts.
_FILE_BYTES = 2 << 30

#: The text fields the cut changes, and nothing else.
CUT_TEXT_FIELDS = ("num_hidden_layers", "layer_types", "ngram_vocab_size_base")


def checkpoint_dir() -> Path | None:
    """The checkpoint under `LLM_MODELS_ROOT`, or None when it is not there."""
    root = llm_models_root()
    path = None if root is None else Path(root) / CHECKPOINT
    if path is None or not (path / "model.safetensors.index.json").is_file():
        return None
    return path


def cut_text_config(text: dict) -> dict:
    """The checkpoint's text_config cut to `CUT_LAYERS` layers and the shrunken n-gram base."""
    cut = copy.deepcopy(text)
    cut["num_hidden_layers"] = CUT_LAYERS
    cut["layer_types"] = list(text["layer_types"][:CUT_LAYERS])
    cut["ngram_vocab_size_base"] = CUT_NGRAM_VOCAB_SIZE_BASE
    assert cut.keys() == text.keys()
    assert {k for k in text if cut[k] != text[k]} <= set(CUT_TEXT_FIELDS)
    return cut


def cut_config(config: dict) -> dict:
    """The checkpoint's config.json with its text_config cut."""
    cut = copy.deepcopy(config)
    cut["text_config"] = cut_text_config(config["text_config"])
    return cut


@dataclass(frozen=True)
class NgramIdSpace:
    """The PLE hash's id space for one text config, as the built-in implementation derives it."""

    head_vocab: tuple[int, ...]
    head_offsets: tuple[int, ...]
    rows: int
    shards: int


def ngram_id_space(text: dict) -> NgramIdSpace:
    """Each head's vocabulary is the `(h + 1)`-th prime after `ngram_vocab_size_base - 1` (the
    first PLE layer's heads), its ids start where the previous head's end, and the table is their
    sum padded to `make_ngram_vocab_size_divisible_by` (`Qwen4ExpNGramEmbedding`)."""
    from tensorrt_llm._torch.modules.qwen4_exp.ple import _find_nth_prime_after

    heads = text["heads_per_ngram"] * (text["ngram_size"] - 1)
    base = text["ngram_vocab_size_base"]
    vocab = tuple(_find_nth_prime_after(base - 1, h + 1) for h in range(heads))
    offsets = tuple(sum(vocab[:h]) for h in range(heads))
    divisor = text["make_ngram_vocab_size_divisible_by"]
    rows = -(-sum(vocab) // divisor) * divisor
    shards = text["split_ngram_parts"]
    assert rows % shards == 0, (rows, shards)
    return NgramIdSpace(vocab, offsets, rows, shards)


def _ple_prefix(text: dict) -> str:
    (ple_layer,) = text["ple_layer_ids"]  # counts from one
    assert ple_layer - 1 < CUT_LAYERS, text["ple_layer_ids"]
    return f"{_LM}.layers.{ple_layer - 1}.ple.ple_embedding"


def _kept(key: str) -> bool:
    """Whether the cut keeps checkpoint tensor `key`; raise for one outside the known namespaces,
    so a tensor the checkpoint gains is not dropped silently."""
    if key.startswith("mtp."):
        return True
    if m := _LAYER_KEY.match(key):
        return int(m.group(1)) < CUT_LAYERS
    if key.startswith((f"{_LM}.", "model.visual.")) or key == "lm_head.weight":
        return True
    raise AssertionError(f"checkpoint tensor {key} is outside the namespaces the cut knows")


def _stamp(source: Path) -> dict:
    index = (source / "model.safetensors.index.json").read_bytes()
    return {
        "format": _CUT_FORMAT,
        "source": str(source),
        "source_index_sha256": hashlib.sha256(index).hexdigest(),
        "num_hidden_layers": CUT_LAYERS,
        "ngram_vocab_size_base": CUT_NGRAM_VOCAB_SIZE_BASE,
    }


def write_cut_checkpoint(source: Path, dest: Path) -> Path:
    """Write the cut of `source` at `dest`, or reuse the one there if it was cut the same way.

    The cut is built beside `dest` and renamed into place, so a run that dies half way leaves no
    `dest` behind and two sessions that race both end with a complete one.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    stamp = _stamp(source)
    if (dest / _STAMP).is_file():
        if json.loads((dest / _STAMP).read_text()) == stamp:
            return dest
    elif dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} holds something other than a cut checkpoint")

    config = json.loads((source / "config.json").read_text())
    cut = cut_config(config)
    space = ngram_id_space(cut["text_config"])
    ple = _ple_prefix(cut["text_config"])
    shard_rows = space.rows // space.shards
    weight_map = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    ngram_shard = re.compile(rf"^{re.escape(ple)}\.ngram_embedding\.shard_(\d+)\.weight$")
    stored_shards = sorted(
        (int(m.group(1)), key) for key in weight_map if (m := ngram_shard.match(key))
    )
    assert [s for s, _ in stored_shards] == list(range(space.shards)), "n-gram shard keys"
    replaced = {f"{ple}.ngram_heads_vocab_sizes", f"{ple}.ngram_heads_offsets"}
    replaced |= {key for _, key in stored_shards}
    assert replaced <= weight_map.keys()
    copied = sorted((k for k in weight_map if _kept(k) and k not in replaced), key=weight_map.get)

    tmp = dest.parent / f".{dest.name}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    index: dict[str, str] = {}
    pending: dict[str, torch.Tensor] = {}
    total = 0

    def flush() -> None:
        nonlocal total
        if not pending:
            return
        name = f"model-{len(set(index.values())) + 1:05d}.safetensors"
        save_file(pending, str(tmp / name), metadata={"format": "pt"})
        for key, tensor in pending.items():
            index[key] = name
            total += tensor.numel() * tensor.element_size()
        pending.clear()

    def add(key: str, tensor: torch.Tensor) -> None:
        pending[key] = tensor.contiguous()
        if sum(t.numel() * t.element_size() for t in pending.values()) >= _FILE_BYTES:
            flush()

    handles: dict[str, object] = {}
    with contextlib.ExitStack() as stack:

        def handle(key: str):
            file = weight_map[key]
            if file not in handles:
                handles[file] = stack.enter_context(
                    safe_open(str(source / file), framework="pt", device="cpu")
                )
            return handles[file]

        for key in copied:
            add(key, handle(key).get_tensor(key))
        # The table's leading rows, read across as many stored shards as they span.
        table, need = [], space.rows
        for _, key in stored_shards:
            if need == 0:
                break
            stored = handle(key).get_slice(key)
            take = min(need, stored.get_shape()[0])
            table.append(stored[0:take])
            need -= take
        assert need == 0, f"the stored table holds fewer than {space.rows} rows"
        table = torch.cat(table)
        for s in range(space.shards):
            # A copy each: safetensors refuses tensors that share storage.
            rows = table[s * shard_rows : (s + 1) * shard_rows].clone()
            add(f"{ple}.ngram_embedding.shard_{s}.weight", rows)
        add(f"{ple}.ngram_heads_vocab_sizes", torch.tensor(space.head_vocab, dtype=torch.int64))
        add(f"{ple}.ngram_heads_offsets", torch.tensor(space.head_offsets, dtype=torch.int64))
        flush()

    (tmp / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": index}, indent=2)
    )
    (tmp / "config.json").write_text(json.dumps(cut, indent=2))
    for entry in sorted(source.iterdir()):
        name = entry.name
        written = name in ("config.json", "model.safetensors.index.json")
        # `config.<model_type>.json` is a full-depth copy of config.json that nothing reads.
        full_depth_config = name.startswith("config.") and name.endswith(".json")
        if not (written or full_depth_config or name.endswith(".safetensors")):
            os.symlink(entry, tmp / name)
    (tmp / _STAMP).write_text(json.dumps(stamp, indent=2))

    if dest.exists():
        shutil.rmtree(dest)
    try:
        os.rename(tmp, dest)
    except OSError:
        # Another session renamed its cut into place first.
        shutil.rmtree(tmp, ignore_errors=True)
        assert json.loads((dest / _STAMP).read_text()) == stamp
    return dest


# ------------------------------------------------------------------------- the runs ---


def cut_llm_options(**overrides) -> dict:
    """The gates' LLM-API options for the cut: CUDA graphs up to batch 8 and a KV budget small
    enough for two engines, one after the other, in one process."""
    options = copy.deepcopy(GATE_OPTIONS)
    options["max_batch_size"] = 8
    options["cuda_graph_config"] = dict(options["cuda_graph_config"], max_batch_size=8)
    options["kv_cache_config"] = dict(options["kv_cache_config"], free_gpu_memory_fraction=0.2)
    options.update(overrides)
    return options


def let_the_target_claim_the_cut(mp: pytest.MonkeyPatch, text: dict) -> None:
    """Let the target's `check_deployment` claim the cut (text config `text`): its pins of the
    fields the cut changes, and only those, read the cut's values until `mp` is undone."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1 import (
        modeling,
    )

    pinned = modeling._TEXT
    missing = [name for name in CUT_TEXT_FIELDS if name not in pinned]
    assert not missing, f"the target's _TEXT no longer pins {missing}; update the cut's patch"
    for name in CUT_TEXT_FIELDS:
        value = text[name]
        mp.setitem(pinned, name, tuple(value) if isinstance(value, list) else value)


@dataclass(frozen=True)
class Completion:
    """One request's prompt and output, with its logits in fp32 on the host (None where the
    request asked for none: speculative decoding returns no logits)."""

    prompt_token_ids: list[int]
    #: `[prompt_len, vocab]`: the prefill's logits at every prompt position.
    context_logits: torch.Tensor | None
    token_ids: list[int]
    #: `[max_tokens, vocab]`: row `i` is the distribution token `i` was taken from.
    generation_logits: torch.Tensor | None
    #: The generated text.
    text: str = ""


@dataclass
class Run:
    implementation: type
    completions: dict[str, list[Completion]]
    load_seconds: float
    generate_seconds: dict[str, float] = field(default_factory=dict)


def greedy_params(max_tokens: int, *, context_logits: bool = True, generation_logits: bool = True):
    """Greedy sampling of `max_tokens` tokens, with the context and generation logits as asked
    (speculative decoding refuses a request for either)."""
    from tensorrt_llm import SamplingParams

    return SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
        top_k=1,
        # Every request runs `max_tokens` steps: no EOS or generation_config stop token ends one.
        ignore_eos=True,
        return_context_logits=context_logits,
        return_generation_logits=generation_logits,
    )


def run_llm(
    model_dir: Path,
    mode: str,
    prompts: dict[str, list[str]],
    max_tokens: int,
    options: dict,
    *,
    claim_cut: dict | None = None,
    params=None,
    on_model=None,
) -> Run:
    """Build one engine on `model_dir` under `modeling_v2=mode`, generate each list in `prompts`
    as one batch, shut it down and free its memory.

    The worker runs in this process (`TLLM_WORKER_USE_SINGLE_PROCESS`), so the implementation it
    built is read off the engine, and with `claim_cut` (the cut text config) the patch of the
    target's pins reaches the route. `params` replaces `greedy_params(max_tokens)`; `on_model`,
    when given, is called with the engine's model once it is built, before the first request
    (to observe what the forward computes).
    """
    from tensorrt_llm import LLM

    params = greedy_params(max_tokens) if params is None else params
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        # Read only by ModelingV2 targets: their step contract, checked on the first forward.
        mp.setenv("TRTLLM_MODELING_V2_VALIDATE", "1")
        if claim_cut is not None:
            let_the_target_claim_the_cut(mp, claim_cut)
        start = time.perf_counter()
        llm = LLM(model=str(model_dir), modeling_v2=mode, **copy.deepcopy(options))
        try:
            model = llm._executor.engine.model_engine.model
            run = Run(
                implementation=type(model),
                completions={},
                load_seconds=time.perf_counter() - start,
            )
            if on_model is not None:
                on_model(model)
            for case, texts in prompts.items():
                start = time.perf_counter()
                outputs = llm.generate(texts, params, use_tqdm=False)
                run.generate_seconds[case] = time.perf_counter() - start
                run.completions[case] = [_completion(out) for out in outputs]
                del outputs
        finally:
            llm.shutdown()
            del llm
            gc.collect()
            torch.cuda.empty_cache()
    return run


def _host_fp32(logits) -> torch.Tensor | None:
    return None if logits is None else logits.detach().float().cpu()


def _completion(output) -> Completion:
    sequence = output.outputs[0]
    return Completion(
        prompt_token_ids=list(output.prompt_token_ids),
        context_logits=_host_fp32(output.context_logits),
        token_ids=list(sequence.token_ids),
        generation_logits=_host_fp32(sequence.generation_logits),
        text=sequence.text,
    )


# ------------------------------------------------------------------ the comparison ---


@dataclass(frozen=True)
class RowAgreement:
    """How a candidate's logit rows agree with the oracle's, row by row."""

    rows: int
    #: The lowest cosine similarity of a row pair.
    min_cosine: float
    #: The 10th-percentile cosine similarity of a row pair.
    p10_cosine: float
    #: The median cosine similarity of a row pair.
    p50_cosine: float
    #: The median `max |candidate - oracle| / max |oracle|` of a row.
    p50_rel_diff: float
    #: The largest `max |candidate - oracle| / max |oracle|` of a row.
    max_rel_diff: float
    #: The row that has `max_rel_diff`.
    worst_row: int
    #: Rows whose argmax is the oracle's, as a fraction.
    argmax_agreement: float

    def __str__(self) -> str:
        return (
            f"{self.rows} rows: cos min {self.min_cosine:.6f} p10 {self.p10_cosine:.6f} "
            f"p50 {self.p50_cosine:.6f}, rel diff p50 {self.p50_rel_diff:.4g} "
            f"max {self.max_rel_diff:.4g} (row {self.worst_row}), "
            f"argmax agreement {self.argmax_agreement:.4f}"
        )


def row_agreement(oracle: torch.Tensor, candidate: torch.Tensor, chunk: int = 256) -> RowAgreement:
    """Compare `[rows, vocab]` logits row by row, in fp64 on the GPU."""
    assert oracle.shape == candidate.shape and oracle.dim() == 2, (oracle.shape, candidate.shape)
    rows = oracle.shape[0]
    assert rows > 0
    cos, rel, agree = [], [], 0
    for start in range(0, rows, chunk):
        a = oracle[start : start + chunk].to("cuda", torch.float64)
        b = candidate[start : start + chunk].to("cuda", torch.float64)
        cos.append(torch.nn.functional.cosine_similarity(a, b, dim=1, eps=1e-30))
        rel.append((b - a).abs().amax(dim=1) / a.abs().amax(dim=1).clamp_min(1e-30))
        agree += int((a.argmax(dim=1) == b.argmax(dim=1)).sum())
    cos, rel = torch.cat(cos), torch.cat(rel)
    return RowAgreement(
        rows=rows,
        min_cosine=float(cos.min()),
        p10_cosine=float(torch.quantile(cos, 0.1)),
        p50_cosine=float(torch.quantile(cos, 0.5)),
        p50_rel_diff=float(torch.quantile(rel, 0.5)),
        max_rel_diff=float(rel.max()),
        worst_row=int(rel.argmax()),
        argmax_agreement=agree / rows,
    )


def top2_margin(logits: torch.Tensor) -> torch.Tensor:
    """Each row's lead of its top logit over the runner-up, relative to the row's max |logit|."""
    top = logits.float().topk(2, dim=-1).values
    return (top[..., 0] - top[..., 1]) / logits.float().abs().amax(dim=-1)
