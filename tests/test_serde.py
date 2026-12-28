"""JSON and TOML never lose or ignore anything in silence."""

import json
import random
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from edgeforge import serde
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.quality import GatePolicy
from edgeforge.contracts.variant import VariantSpec

POLICY = """
family = "synthetic"
minimum_sqnr_db = 20.0

[[suites]]
suite = "stripes"
equivalent = 0.02
acceptable = 0.05
"""


def written(folder: Path, text: str) -> Path:
    path = folder / "file.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_policy_is_read_from_toml(tmp_path: Path) -> None:
    policy = serde.load_toml(GatePolicy, written(tmp_path, POLICY))
    assert (policy.family, policy.suites[0].acceptable, policy.alpha) == ("synthetic", 0.05, 0.05)


@pytest.mark.parametrize(
    ("text", "where"),
    [(POLICY + "aceptable = 0.5\n", r"suites\.0\.aceptable"), ("margin = 1\n" + POLICY, "does not have: margin")],
)
def test_a_key_that_nobody_reads_is_an_error(tmp_path: Path, text: str, where: str) -> None:
    with pytest.raises(serde.UnknownField, match=where):
        serde.load_toml(GatePolicy, written(tmp_path, text))


def test_a_value_of_another_type_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="minimum_sqnr_db"):
        serde.load_toml(GatePolicy, written(tmp_path, POLICY.replace("20.0", '"20"')))


def test_defaults_are_filled_and_written() -> None:
    variant = serde.rebuild(VariantSpec, {"name": "fp32", "family": "synthetic", "preset": "tiny"})
    assert variant.recipe.name == "onnx_float"
    assert serde.loads(VariantSpec, serde.dumps(variant)) == variant


values: st.SearchStrategy[Json] = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False) | st.text(),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(), inner, max_size=4),
    max_leaves=12,
)


@given(st.dictionaries(st.text(), values, max_size=6), st.randoms(use_true_random=False))
def test_a_fingerprint_depends_on_the_content_and_not_on_its_order(
    value: dict[str, Json], chance: random.Random
) -> None:
    keys = list(value)
    chance.shuffle(keys)
    assert serde.fingerprint({key: value[key] for key in keys}) == serde.fingerprint(value)
    assert serde.fingerprint(json.loads(json.dumps(value))) == serde.fingerprint(value)
    assert serde.fingerprint({**value, "one more": 1}) != serde.fingerprint(value)
