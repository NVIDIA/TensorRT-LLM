import random

import datasets


def preprocess(text):
    if text is None:
        return " "
    return text.strip()


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:

    def _process_doc(doc, rng: random.Random):
        choices = [
            preprocess(doc["Incorrect Answer 1"]),
            preprocess(doc["Incorrect Answer 2"]),
            preprocess(doc["Incorrect Answer 3"]),
            preprocess(doc["Correct Answer"]),
        ]

        rng.shuffle(choices)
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

    # Dataset.map hashes its explicit inputs, but cannot see module-level RNG state.
    # Use a local copy so a cache hit and a fresh map leave the caller's RNG unchanged.
    choice_rng = random.Random()
    choice_rng.setstate(random.getstate())
    return dataset.map(_process_doc, fn_kwargs={"rng": choice_rng})
