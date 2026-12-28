# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_llm.evaluate.audio_asr import _compute_wer

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    ("prediction", "reference"),
    [("naïve", "naive"), ("naive", "naïve"), ("Muñoz", "Munoz"), ("re\u0301sume", "resume")],
)
def test_diacritics_do_not_split_wer_words(prediction, reference):
    wer, (sample,) = _compute_wer([prediction], [reference])

    assert sample.prediction_words == sample.reference_words == 1
    assert sample.edits == 0
    assert wer == 0.0


def test_punctuation_still_separates_wer_words():
    wer, (sample,) = _compute_wer(["north east"], ["North–East!"])

    assert sample.prediction_words == sample.reference_words == 2
    assert sample.edits == 0
    assert wer == 0.0
