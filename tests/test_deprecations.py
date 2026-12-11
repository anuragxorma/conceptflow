"""
What ConceptFlow 0.7.0 deprecates keeps working, warns once per use with a
DeprecationWarning that points at the caller's line, and says what to use
instead and when it will be removed (docs/api-stability.md).
"""

import math
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from conceptflow import (
    ConceptLattice,
    FormalContext,
    IncompleteContext,
    ManyValuedContext,
)
from conceptflow.algorithms import strict_subconcept_of, subconcept_of
from conceptflow.exploration import ExplorationBuilder
from conceptflow.preprocessing import ConceptualScaler, NominalScale, ThresholdScale


def deprecation(match):
    """Expect exactly one DeprecationWarning, reported for this file."""
    class Check:
        def __enter__(self):
            self.recorder = warnings.catch_warnings(record=True)
            self.caught = self.recorder.__enter__()
            warnings.simplefilter("always")
            return self

        def __exit__(self, *exc):
            self.recorder.__exit__(*exc)
            if exc[0] is not None:
                return False
            ours = [w for w in self.caught if issubclass(w.category, DeprecationWarning)]
            assert len(ours) == 1, [str(w.message) for w in ours]
            assert re.search(match, str(ours[0].message))
            assert "0.8.0" in str(ours[0].message)
            assert ours[0].filename == __file__, ours[0].filename
            return False

    return Check()


# ---------------------------------------------------------------------------
# A single string as names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: FormalContext(objects="ab", attributes=["x"], incidence=[[1], [0]]),
        lambda: FormalContext.from_array([[1], [0]], objects="ab"),
        lambda: IncompleteContext.from_array([[1], [None]], objects="ab"),
        lambda: ManyValuedContext.from_array([[1], [2]], objects="ab"),
        lambda: ManyValuedContext(objects="ab", attributes=["x"], data=[[1], [2]]),
    ],
)
def test_a_string_of_object_names_warns_and_still_gives_one_name_per_character(make):
    with deprecation("single string as object names"):
        context = make()
    assert context.objects == ("a", "b")


def test_a_string_of_attribute_names_warns():
    with deprecation("single string as attribute names"):
        context = FormalContext.from_array([[1, 0]], attributes="xy")
    assert context.attributes == ("x", "y")
    with deprecation("single string as attribute names"):
        IncompleteContext(objects=["g"], attributes="xy",
                          certain=[[True, False]], unknown=[[False, True]])


def test_adding_names_as_a_string_warns():
    context = FormalContext.from_array([[1]], objects=["g"], attributes=["m"])
    with deprecation("single string as object names"):
        bigger = context.add_objects("ab", [[1], [0]])
    assert bigger.objects == ("g", "a", "b")
    with deprecation("single string as attribute names"):
        wider = context.add_attributes("n", [[0]])
    assert wider.attributes == ("m", "n")


def test_lists_of_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        FormalContext.from_array([[1], [0]], objects=["ab", "c"], attributes=("x",))
        FormalContext.from_array([[1], [0]], objects=np.array(["a", "b"]))
        FormalContext.from_array([[1], [0]], objects=pd.Index(["a", "b"]))
        FormalContext.from_dataframe(pd.DataFrame({"x": [1, 0]}, index=["a", "b"]))


def test_restricting_a_many_valued_context_to_one_named_object():
    mvc = ManyValuedContext.from_array([[1], [2], [3]], objects=["ab", "a", "b"])
    assert mvc.restrict_objects("ab").objects == ("ab",)
    assert mvc.restrict_objects(["a", "b"]).objects == ("a", "b")


# ---------------------------------------------------------------------------
# Comparing concepts
# ---------------------------------------------------------------------------


def lattice():
    return ConceptLattice.from_context(
        FormalContext.from_array([[1, 0], [0, 1], [1, 1]], objects=list("abc"))
    )


def test_comparing_concepts_warns_and_still_gives_the_subconcept_order():
    concepts = lattice().concepts
    for a in concepts:
        for b in concepts:
            with deprecation("Comparing concepts"):
                assert (a <= b) == subconcept_of(a, b)
            with deprecation("Comparing concepts"):
                assert (a < b) == strict_subconcept_of(a, b)
            with deprecation("Comparing concepts"):
                assert (a >= b) == subconcept_of(b, a)
            with deprecation("Comparing concepts"):
                assert (a > b) == strict_subconcept_of(b, a)


def test_equality_hashing_and_sorting_with_a_key_do_not_warn():
    concepts = lattice().concepts
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert concepts[0] == concepts[0]
        assert len(set(concepts)) == len(concepts)
        sorted(concepts, key=lambda c: len(c.extent))
        assert (concepts[0] == "concept") is False


def test_comparing_a_concept_with_something_else_is_a_type_error():
    concept = lattice().concepts[0]
    with pytest.raises(TypeError):
        concept < 1  # noqa: B015


# ---------------------------------------------------------------------------
# ThresholdScale thresholds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threshold", ["10", b"10", True, math.nan, np.nan])
def test_thresholds_that_are_not_numbers_warn(threshold):
    with deprecation("ThresholdScale threshold"):
        scale = ThresholdScale("x", [threshold])
    assert len(scale.binary_attributes(None)) == 1


def test_numbers_and_dates_as_thresholds_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        ThresholdScale("x", [1, 2.5, np.float64(3), np.int64(4), math.inf])
        dates = ThresholdScale("day", [pd.Timestamp("2026-01-01")])
        data = pd.DataFrame({"day": pd.to_datetime(["2025-12-31", "2026-02-01"])})
        scaled = ConceptualScaler(scales=[dates], output="dataframe").fit_transform(data)
    assert scaled.iloc[:, 0].tolist() == [False, True]


# ---------------------------------------------------------------------------
# include_bottom
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, False])
def test_include_bottom_warns_and_changes_nothing(value):
    data = ManyValuedContext.from_dataframe(
        pd.DataFrame({"a": ["x", "y", "x"], "b": ["u", "u", "v"]}, index=list("pqr"))
    )
    builder = ExplorationBuilder(data)
    root = builder.root("root", [NominalScale("a")])
    expected = [c.name for c in builder.expand_all(root, [NominalScale("b")])]
    with deprecation("include_bottom"):
        children = builder.expand_all(root, [NominalScale("b")], include_bottom=value)
    assert [c.name for c in children] == expected
