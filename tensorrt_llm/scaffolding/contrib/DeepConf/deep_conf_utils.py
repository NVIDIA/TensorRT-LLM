# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import random
from collections import Counter, deque
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Mapping

import numpy as np

from tensorrt_llm.scaffolding import GenerationTask, extract_answer_from_boxed

if TYPE_CHECKING:
    from tensorrt_llm.executor.logprobs import Logprob


@dataclass
class ConfidenceInfo:
    conf_grouped: float = 0.0
    conf_group_size: int = 128
    conf_threshold: float = 0.0
    conf_list: list[float] = field(default_factory=list)
    conf_group_list: deque[float] = field(default_factory=deque)
    avg_conf_group_list: list[float] = field(default_factory=list)

    def get_min_conf_grouped(self):
        if len(self.avg_conf_group_list) == 0:
            print(
                f"Warning: no valid conf group yet, maybe you should decrease conf_group_size"
            )
            return self.conf_threshold
        return min(self.avg_conf_group_list)

    def should_stop(self):
        return self.avg_conf_group_list[-1] < self.conf_threshold if len(
            self.conf_list) >= self.conf_group_size else False

    def get_statistics(self,
                       tail_tokens: int = 2048,
                       bottom_percent: float = 0.1):
        # global mean confidence
        self.mean_conf = np.mean(self.conf_list)

        # tail mean confidence
        tail_conf_list = self.conf_list[-tail_tokens:] if len(
            self.conf_list) > tail_tokens else self.conf_list
        self.tail_mean_conf = np.mean(tail_conf_list)

        # bottom window mean confidence and min window confidence
        if len(self.avg_conf_group_list) == 0:
            self.bottom_window_mean_conf = np.mean(self.conf_list)
            self.min_window_conf = self.bottom_window_mean_conf
        else:
            num_bottom = max(
                1, int(len(self.avg_conf_group_list) * bottom_percent))
            if num_bottom == 1:
                self.bottom_window_mean_conf = np.min(self.avg_conf_group_list)
            else:
                self.bottom_window_mean_conf = np.mean(
                    np.partition(self.avg_conf_group_list,
                                 num_bottom - 1)[:num_bottom])
            self.min_window_conf = np.min(self.avg_conf_group_list)

    def update_confidence_info(self, token_dict: Mapping[int, 'Logprob'],
                               token_id: int):
        mean_logprob = np.mean(
            [logprob_obj.logprob for logprob_obj in token_dict.values()])
        new_conf = round(-mean_logprob, 3)
        self.conf_list.append(new_conf)
        self.conf_grouped += new_conf
        self.conf_group_list.append(new_conf)
        if len(self.conf_group_list) > self.conf_group_size:
            self.conf_grouped -= self.conf_group_list.popleft()
        if len(self.conf_group_list) == self.conf_group_size:
            self.avg_conf_group_list.append(self.conf_grouped /
                                            self.conf_group_size)


def basic_majority_vote(tasks: List[GenerationTask], answers,
                        **kwargs) -> GenerationTask:
    majority_answer = Counter(answers).most_common(1)[0][0]
    return tasks[answers.index(majority_answer)]


def weighted_majority_vote(tasks: List[GenerationTask],
                           answers,
                           confidences,
                           filter_top_percent=1.0,
                           type="",
                           **kwargs) -> GenerationTask:
    if filter_top_percent < 1.0:
        sorted_indices = np.argsort(confidences)[::-1]
        num_keep = max(1, int(len(confidences) * filter_top_percent))
        save_indices = sorted_indices[:num_keep].tolist()

        tasks = [tasks[i] for i in save_indices]
        answers = [answers[i] for i in save_indices]
        confidences = [confidences[i] for i in save_indices]

    answer_to_weights = {}
    for answer, confidence in zip(answers, confidences):
        answer_to_weights[answer] = answer_to_weights.get(answer,
                                                          0.0) + confidence
    majority_answer = max(answer_to_weights, key=answer_to_weights.get)
    return tasks[answers.index(majority_answer)]


def majority_vote(tasks_list: List[List[GenerationTask]],
                  vote_policy: str = 'majority') -> GenerationTask:
    tasks = [tasks[0] for tasks in tasks_list]
    if not tasks:
        raise ValueError("DeepConf voting requires at least one sample.")
    output_token_num = sum(
        len(task.output_tokens) if task.output_tokens is not None else (
            task.usage_completion_tokens or 0) for task in tasks)
    for task in tasks:
        task.customized_result_fields[
            'extracted_answer'] = extract_answer_from_boxed(task.output_str
                                                            or "")
    valid_tasks = [
        task for task in tasks
        if task.customized_result_fields['extracted_answer']
    ]

    winners = _vote_by_policy(valid_tasks) if valid_tasks else {}
    if vote_policy == "majority":
        vote_policy = "basic_majority_vote"
    # Keep worker extensions such as result and isolate the vote metadata.
    winner = copy(winners[vote_policy] if winners else random.choice(tasks))
    winner.customized_result_fields = {
        **winner.customized_result_fields,
        "vote_policy_to_voted_task": winners,
        "vote_policy_to_answer": {
            policy: task.customized_result_fields["extracted_answer"]
            for policy, task in winners.items()
        },
        "output_token_num": output_token_num,
    }
    return winner


def _vote_by_policy(
        valid_tasks: List[GenerationTask]) -> dict[str, GenerationTask]:

    answers = [
        task.customized_result_fields['extracted_answer']
        for task in valid_tasks
    ]
    confidences = [
        task.customized_result_fields['confidence_info'] for task in valid_tasks
    ]
    for confidence in confidences:
        confidence.get_statistics()

    mean_confs = [conf.mean_conf for conf in confidences]
    tail_confs = [conf.tail_mean_conf for conf in confidences]
    bottom_window_confs = [conf.bottom_window_mean_conf for conf in confidences]
    min_window_confs = [conf.min_window_conf for conf in confidences]
    return {
        'single_vote':
        random.choice(valid_tasks),
        'basic_majority_vote':
        basic_majority_vote(valid_tasks, answers=answers),
        'mean_confidence_weighted':
        weighted_majority_vote(valid_tasks,
                               answers=answers,
                               confidences=mean_confs),
        'tail_confidence_weighted':
        weighted_majority_vote(valid_tasks,
                               answers=answers,
                               confidences=tail_confs),
        'bottom_window_weighted':
        weighted_majority_vote(valid_tasks,
                               answers=answers,
                               confidences=bottom_window_confs),
        'min_window_weighted':
        weighted_majority_vote(valid_tasks,
                               answers=answers,
                               confidences=min_window_confs),
        'top10_tail_filtered':
        weighted_majority_vote(valid_tasks,
                               answers=answers,
                               confidences=tail_confs,
                               filter_top_percent=0.1),
        'top10_bottom_window_filtered':
        weighted_majority_vote(valid_tasks,
                               answers=answers,
                               confidences=bottom_window_confs,
                               filter_top_percent=0.1),
    }
