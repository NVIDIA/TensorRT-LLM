import hashlib
import random

import datasets


def preprocess(text):
    if text is None:
        return " "
    return text.strip()


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    # Derive seed from global RNG state without advancing it so repeated process_docs
    # calls within one evaluation (request building and scoring) produce identical orders.
    state_bytes = repr(random.getstate()).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(state_bytes).digest()[:8], "little")

    def _process_doc(doc, idx):
        choices = [
            preprocess(doc["Incorrect Answer 1"]),
            preprocess(doc["Incorrect Answer 2"]),
            preprocess(doc["Incorrect Answer 3"]),
            preprocess(doc["Correct Answer"]),
        ]

        random.Random(seed ^ idx).shuffle(choices)
        correct_answer_index = choices.index(preprocess(doc["Correct Answer"]))

        out_doc = {
            "choice1": choices[0],
            "choice2": choices[1],
            "choice3": choices[2],
            "choice4": choices[3],
            "choices": [choices[0], choices[1], choices[2], choices[3]],
            "answer": f"{chr(65 + correct_answer_index)}",
        }
        return out_doc

    return dataset.map(_process_doc, with_indices=True)
