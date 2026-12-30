"""JSON and TOML never lose or ignore anything in silence."""

import json
import math
import random
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from edgeforge import serde
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.quality import GatePolicy, Interval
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
    with pytest.raises(serde.Unreadable, match=where):
        serde.load_toml(GatePolicy, written(tmp_path, text))


@pytest.mark.parametrize(
    ("text", "where"),
    [
        (POLICY.replace("20.0", '"20"'), "minimum_sqnr_db: Input should be a valid number"),
        (POLICY.replace("acceptable = 0.05", ""), r"suites\.0\.acceptable: Field required"),
        (POLICY.replace("20.0", "2026-12-28"), "date"),
        (POLICY.replace("20.0", ""), "line 3"),
    ],
)
def test_the_message_says_which_file_and_which_key(tmp_path: Path, text: str, where: str) -> None:
    with pytest.raises(serde.Unreadable, match=rf"file\.toml: .*{where}"):
        serde.load_toml(GatePolicy, written(tmp_path, text))


@pytest.mark.parametrize("wrong", [math.nan, math.inf, -math.inf])
def test_a_number_that_json_does_not_have_is_refused(tmp_path: Path, wrong: float) -> None:
    """Written as `null`, nobody could read the record again."""
    for record in (Interval(wrong, 0.0, 1.0), {"margins": [wrong]}):
        with pytest.raises(ValueError, match="not JSON compliant"):
            serde.dumps(record)
    with pytest.raises(serde.Unreadable, match=r"file\.toml: .*not JSON compliant"):
        serde.load_toml(GatePolicy, written(tmp_path, POLICY.replace("20.0", str(wrong))))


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
