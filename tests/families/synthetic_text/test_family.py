"""The simple method that a network has to beat."""

import numpy as np

from edgeforge.contracts.quality import Split
from edgeforge.families.synthetic_text.family import WORDS, SyntheticTextFamily, documents


def test_the_frequency_of_the_words_comes_from_the_training_documents() -> None:
    seen = np.bincount(documents(Split.TRAIN)[:, 1:].ravel(), minlength=WORDS) + 1
    expected = -np.log(seen / seen.sum())[documents(Split.VALIDATION)[:, 1:]].sum(1)
    found = SyntheticTextFamily().baselines("next-word", Split.VALIDATION)["word-frequency"]
    np.testing.assert_allclose(found.value, expected)
