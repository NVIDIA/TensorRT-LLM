import errno
import json
import math
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np


def generate_text_dataset(input_ids, output_lens, task_ids=None, lora_config=None):
    for i, input_tokens in enumerate(input_ids):
        d = {"task_id": i, "input_ids": input_tokens, "output_tokens": output_lens[i]}

        # Add LoRA request if task_ids indicate LoRA usage
        if task_ids is not None and lora_config is not None:
            task_id = task_ids[i]
            if task_id != -1:  # -1 means no LoRA
                d["lora_request"] = {
                    "lora_name": f"lora_{task_id}",
                    "lora_int_id": task_id,
                    "lora_path": os.path.join(lora_config.get("lora_dir", "loras"), str(task_id)),
                }

        yield json.dumps(d, separators=(",", ":"), ensure_ascii=False)


def generate_multi_turn_dataset(all_turns, input_ids, all_metadata, output_lens):
    for i, turns in enumerate(all_turns):
        d = {
            "task_id": i,
            "turns": turns,
            "output_tokens": output_lens[i],
        }
        if input_ids[i] is not None:
            d["input_ids"] = input_ids[i]
        if i < len(all_metadata) and all_metadata[i]:
            d.update(all_metadata[i])
        yield json.dumps(d, separators=(",", ":"), ensure_ascii=False)


def generate_multimodal_dataset(multimodal_texts, multimodal_image_paths, output_lens):
    for i, (text, image_paths) in enumerate(zip(multimodal_texts, multimodal_image_paths)):
        d = {
            "task_id": i,
            "prompt": text,
            "media_paths": image_paths,
            "output_tokens": output_lens[i],
        }
        yield json.dumps(d, separators=(",", ":"), ensure_ascii=False)


def get_list_of_delays(delay_dist, mean_time_bet_reqs, num_reqs, random_seed):
    if delay_dist == "constant":
        delays = [mean_time_bet_reqs] * num_reqs
    elif delay_dist == "exponential_dist":
        delays = get_exponential_dist_delays(mean_time_bet_reqs, num_reqs, random_seed)

    return delays


def get_exponential_dist_delays(mean_time_bet_reqs, num_reqs, random_seed):
    # set seed for determinism
    np.random.seed(random_seed)
    return np.random.exponential(mean_time_bet_reqs, num_reqs).tolist()


def get_norm_dist_lengths(mean, stdev, num_reqs, random_seed):
    # set seed for determinism
    np.random.seed(random_seed)
    numbers_list = np.random.normal(loc=mean, scale=stdev, size=num_reqs).tolist()
    return [max(1, math.ceil(x)) for x in numbers_list]


def get_unif_dist_lengths(min_len, max_len, num_reqs, random_seed):
    # set seed for determinism
    rng = np.random.default_rng(random_seed)
    numbers = rng.integers(low=min_len, high=max_len + 1, size=num_reqs)
    return numbers.tolist()


def gen_random_tokens(ip_lens, tokenizer, random_seed):
    def get_sample_from_population(population_range, sample_size):
        # random.sample can not sample a value more than once. hence the check
        if sample_size < len(population_range):
            sample = random.sample(population_range, sample_size)
        else:
            sample = random.choices(population_range, k=sample_size)

        return sample

    random.seed(random_seed)
    for ip_len in ip_lens:
        start_ids = get_sample_from_population(range(0, tokenizer.vocab_size), ip_len)
        # Make sure it does not contain EOS token
        eos_id = tokenizer.encode(tokenizer.eos_token, add_special_tokens=False)
        while set(eos_id).issubset(start_ids):
            tmp_id = (eos_id[0] + 1) % tokenizer.vocab_size
            start_ids = [tmp_id if element == eos_id[0] else element for element in start_ids]
        yield start_ids


def write_dataset_to_file(dataset_generator, output_file, *, stage_rows=False):
    lines = (item + "\n" for item in dataset_generator)
    if output_file is None:
        if stage_rows:
            # A tokenizer failure must not send a valid-looking prefix down a pipeline.
            with tempfile.TemporaryFile(
                mode="w+", encoding="utf-8", errors="surrogatepass", newline=""
            ) as staged:
                staged.writelines(lines)
                staged.seek(0)
                shutil.copyfileobj(staged, sys.stdout)
        else:
            sys.stdout.writelines(lines)
        return

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if not stage_rows:
        with output_file.open("w") as output:
            output.writelines(lines)
        return

    if not os.path.lexists(output_file):
        # Generate on the destination filesystem and publish the complete file in one step.
        with tempfile.TemporaryDirectory(
            dir=output_file.parent, prefix=".trtllm-dataset-"
        ) as directory:
            # The private directory must be traversable even if the output umask clears owner bits.
            os.chmod(directory, 0o700)
            staged_path = Path(directory) / "rows"
            with staged_path.open("w") as staged:
                staged.writelines(lines)
            try:
                os.link(staged_path, output_file)
                return
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
                    raise
                # Filesystems without hard links and targets created concurrently use normal
                # open semantics, including following symlinks and retaining existing file modes.
                # The unpublished inode is private; even a write-only creation mask allows readback.
                staged_path.chmod(0o600)
                with staged_path.open() as staged, output_file.open("w") as output:
                    shutil.copyfileobj(staged, output)
        return

    # Preserve the existing inode, permissions, and links when overwriting a destination.
    with tempfile.TemporaryFile(mode="w+") as staged:
        staged.writelines(lines)
        staged.seek(0)
        with output_file.open("w") as output:
            shutil.copyfileobj(staged, output)
