import numpy as np
import pandas as pd
import pytest

from conceptflow import ManyValuedContext
from conceptflow.preprocessing import (
    BiordinalScale,
    ContranominalScale,
    DichotomicScale,
    GeneralScale,
    InterordinalScale,
    NominalScale,
    OrdinalScale,
    ThresholdScale,
)


def make_context():
    return ManyValuedContext.from_dataframe(
        pd.DataFrame(
            {
                "color": ["red", "blue", "red"],
                "risk": ["low", "medium", "high"],
                "score": [20, 45, 80],
                "flag": ["yes", "no", "yes"],
            },
            index=["g1", "g2", "g3"],
        )
    )


def test_nominal_scale_binary_attributes():
    mvc = make_context()
    scale = NominalScale("color")

    assert scale.binary_attributes(mvc) == ["color=blue", "color=red"]


def test_nominal_scale_encode_value():
    mvc = make_context()
    scale = NominalScale("color")

    assert scale.encode_value("red", mvc) == {
        "color=blue": False,
        "color=red": True,
    }


def test_contranominal_scale_encode_value():
    mvc = make_context()
    scale = ContranominalScale("color")

    assert scale.binary_attributes(mvc) == ["color!=blue", "color!=red"]
    assert scale.encode_value("red", mvc) == {
        "color!=blue": True,
        "color!=red": False,
    }


def test_dichotomic_scale_encode_value():
    mvc = make_context()
    scale = DichotomicScale("flag", true_value="yes", false_value="no")

    assert scale.binary_attributes(mvc) == ["flag=yes", "flag=no"]
    assert scale.encode_value("yes", mvc) == {
        "flag=yes": True,
        "flag=no": False,
    }


def test_dichotomic_scale_rejects_invalid_value():
    mvc = make_context()
    scale = DichotomicScale("flag", true_value="yes", false_value="no")

    with pytest.raises(ValueError):
        scale.encode_value("maybe", mvc)


def test_ordinal_scale_ge():
    mvc = make_context()
    scale = OrdinalScale(
        "risk",
        levels=["low", "medium", "high"],
        mode="ge",
    )

    assert scale.binary_attributes(mvc) == [
        "risk>=low",
        "risk>=medium",
        "risk>=high",
    ]
    assert scale.encode_value("medium", mvc) == {
        "risk>=low": True,
        "risk>=medium": True,
        "risk>=high": False,
    }


def test_ordinal_scale_le():
    mvc = make_context()
    scale = OrdinalScale(
        "risk",
        levels=["low", "medium", "high"],
        mode="le",
    )

    assert scale.encode_value("medium", mvc) == {
        "risk<=low": False,
        "risk<=medium": True,
        "risk<=high": True,
    }


def test_ordinal_scale_exact():
    mvc = make_context()
    scale = OrdinalScale(
        "risk",
        levels=["low", "medium", "high"],
        mode="exact",
    )

    assert scale.encode_value("medium", mvc) == {
        "risk=low": False,
        "risk=medium": True,
        "risk=high": False,
    }


def test_ordinal_scale_rejects_duplicate_levels():
    with pytest.raises(ValueError):
        OrdinalScale("risk", levels=["low", "low"])


def test_ordinal_scale_rejects_unknown_value():
    mvc = make_context()
    scale = OrdinalScale("risk", levels=["low", "medium", "high"])

    with pytest.raises(ValueError):
        scale.encode_value("extreme", mvc)


def test_threshold_scale_binary_attributes():
    mvc = make_context()
    scale = ThresholdScale("score", thresholds=[60, 30])

    assert scale.binary_attributes(mvc) == ["score>=30", "score>=60"]


def test_threshold_scale_encode_value():
    mvc = make_context()
    scale = ThresholdScale("score", thresholds=[30, 60])

    assert scale.encode_value(45, mvc) == {
        "score>=30": True,
        "score>=60": False,
    }


def test_threshold_scale_rejects_duplicate_thresholds():
    with pytest.raises(ValueError):
        ThresholdScale("score", thresholds=[30, 30])


def test_threshold_scale_le_and_both_modes():
    le = ThresholdScale("score", thresholds=[60, 30], mode="le")
    assert le.binary_attributes(None) == ["score<=30", "score<=60"]
    assert le.encode_value(45, None) == {"score<=30": False, "score<=60": True}
    assert le.encode_value(30, None) == {"score<=30": True, "score<=60": True}

    both = ThresholdScale("score", thresholds=[60, 30], mode="BOTH")
    assert both.mode == "both"
    assert both.binary_attributes(None) == ["score<=30", "score<=60", "score>=30", "score>=60"]
    assert both.encode_value(60, None) == {
        "score<=30": False, "score<=60": True, "score>=30": True, "score>=60": True,
    }
    with pytest.raises(TypeError, match="numeric thresholds"):
        both.encode_value("high", None)


@pytest.mark.parametrize("mode", ["gt", "", None, 1, "exact"])
def test_threshold_scale_rejects_unknown_modes(mode):
    with pytest.raises(ValueError, match="mode"):
        ThresholdScale("score", thresholds=[30], mode=mode)


def test_threshold_scale_pickled_without_a_mode_is_ge():
    scale = ThresholdScale("score", thresholds=[30])
    del scale.mode  # as pickled by ConceptFlow 0.6
    assert scale.binary_attributes(None) == ["score>=30"]
    assert scale.encode_value(45, None) == {"score>=30": True}


def test_interordinal_scale_binary_attributes():
    mvc = make_context()
    scale = InterordinalScale("risk", levels=["low", "medium", "high"])

    assert scale.binary_attributes(mvc) == [
        "risk<=low",
        "risk<=medium",
        "risk<=high",
        "risk>=low",
        "risk>=medium",
        "risk>=high",
    ]


def test_interordinal_scale_encode_value():
    mvc = make_context()
    scale = InterordinalScale("risk", levels=["low", "medium", "high"])

    assert scale.encode_value("medium", mvc) == {
        "risk<=low": False,
        "risk>=low": True,
        "risk<=medium": True,
        "risk>=medium": True,
        "risk<=high": True,
        "risk>=high": False,
    }


def test_general_scale():
    mvc = make_context()
    scale = GeneralScale(
        "risk",
        mapping={
            "low": ["acceptable"],
            "medium": ["acceptable", "needs_review"],
            "high": ["needs_review", "dangerous"],
        },
        attribute_order=["acceptable", "needs_review", "dangerous"],
    )

    assert scale.binary_attributes(mvc) == [
        "acceptable",
        "needs_review",
        "dangerous",
    ]
    assert scale.encode_value("medium", mvc) == {
        "acceptable": True,
        "needs_review": True,
        "dangerous": False,
    }


def test_general_scale_rejects_unknown_value():
    mvc = make_context()
    scale = GeneralScale(
        "risk",
        mapping={"low": ["acceptable"]},
    )

    with pytest.raises(ValueError):
        scale.encode_value("medium", mvc)


# ---------------------------------------------------------------------------
# BiordinalScale
# ---------------------------------------------------------------------------


def test_biordinal_scale_with_levels_and_a_neutral_middle():
    scale = BiordinalScale("answer", levels=[1, 2, 3, 4, 5], lower=[1, 2], upper=[4, 5])

    assert scale.binary_attributes(None) == [
        "answer<=1", "answer<=2", "answer>=4", "answer>=5",
    ]
    assert scale.domain(None) == [1, 2, 3, 4, 5]
    encoded = {v: [k for k, holds in scale.encode_value(v, None).items() if holds]
               for v in [1, 2, 3, 4, 5]}
    assert encoded == {
        1: ["answer<=1", "answer<=2"],
        2: ["answer<=2"],
        3: [],
        4: ["answer>=4"],
        5: ["answer>=4", "answer>=5"],
    }


def test_biordinal_scale_levels_default_to_lower_then_upper():
    scale = BiordinalScale("rating", lower=["bad", "poor"], upper=["good", "excellent"])

    assert scale.domain(None) == ["bad", "poor", "good", "excellent"]
    assert scale.binary_attributes(None) == [
        "rating<=bad", "rating<=poor", "rating>=good", "rating>=excellent",
    ]
    assert scale.encode_value("poor", None) == {
        "rating<=bad": False, "rating<=poor": True,
        "rating>=good": False, "rating>=excellent": False,
    }
    with pytest.raises(ValueError, match="declared levels"):
        scale.encode_value("average", None)


def test_biordinal_scale_sorts_lower_and_upper_by_the_levels():
    scale = BiordinalScale("v", levels=["a", "b", "c", "d"], lower=["b", "a"], upper=["d", "c"])

    assert scale.binary_attributes(None) == ["v<=a", "v<=b", "v>=c", "v>=d"]


def test_biordinal_scale_with_thresholds():
    scale = BiordinalScale("score", lower_thresholds=[40, 20], upper_thresholds=[70])

    assert scale.binary_attributes(None) == ["score<=20", "score<=40", "score>=70"]
    assert scale.domain(None) is None
    assert scale.encode_value(20, None) == {"score<=20": True, "score<=40": True,
                                            "score>=70": False}
    assert scale.encode_value(55.5, None) == {"score<=20": False, "score<=40": False,
                                              "score>=70": False}
    assert scale.encode_value(70, None)["score>=70"]
    with pytest.raises(TypeError, match="numeric thresholds"):
        scale.encode_value("high", None)


def test_biordinal_scale_names():
    scale = BiordinalScale(
        "PAIAB", lower_thresholds=[2], upper_thresholds=[4],
        names={2: "PAIAB low", 4: "PAIAB high"},
    )
    assert scale.binary_attributes(None) == ["PAIAB low", "PAIAB high"]

    partly = BiordinalScale("v", lower=[1, 2], upper=[3], names={3: "v high"})
    assert partly.binary_attributes(None) == ["v<=1", "v<=2", "v high"]


def test_biordinal_scale_replaces_a_hand_made_general_scale():
    from conceptflow.preprocessing import ConceptualScaler

    data = pd.DataFrame({"PAIAB": [1, 2, 3, 4, 5, 2, 3, 5]})
    general = GeneralScale(
        "PAIAB",
        {v: ["PAIAB low"] if v <= 2 else ["PAIAB high"] if v >= 4 else []
         for v in [1, 2, 3, 4, 5]},
        attribute_order=["PAIAB low", "PAIAB high"],
    )
    biordinal = BiordinalScale(
        "PAIAB", lower_thresholds=[2], upper_thresholds=[4],
        names={2: "PAIAB low", 4: "PAIAB high"},
    )
    expected = ConceptualScaler(scales=[general], output="dataframe").fit_transform(data)
    result = ConceptualScaler(scales=[biordinal], output="dataframe").fit_transform(data)
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "non-empty lower"),
        ({"lower": [1]}, "non-empty upper"),
        ({"upper": [1]}, "non-empty lower"),
        ({"lower": [], "upper": [2]}, "non-empty lower"),
        ({"lower": [1, 1], "upper": [2]}, "lower values must be unique"),
        ({"lower": [1, 2], "upper": [2, 3]}, "in both lower and upper"),
        ({"levels": [1, 2, 3], "lower": [3], "upper": [1]}, "must come after"),
        ({"levels": [1, 2, 3], "lower": [2], "upper": [2.5]}, "not in levels"),
        ({"levels": [1, 1, 2], "lower": [1], "upper": [2]}, "levels must be unique"),
        ({"levels": [], "lower": [1], "upper": [2]}, "levels must not be empty"),
        ({"lower_thresholds": [2]}, "non-empty upper_thresholds"),
        ({"lower_thresholds": [2], "upper_thresholds": [2]}, "smaller than every upper"),
        ({"lower_thresholds": [5], "upper_thresholds": [1]}, "smaller than every upper"),
        ({"lower_thresholds": [1, 1], "upper_thresholds": [2]}, "must be unique"),
        ({"lower_thresholds": [float("nan")], "upper_thresholds": [2]}, "finite numbers"),
        ({"lower_thresholds": [1], "upper_thresholds": [float("inf")]}, "finite numbers"),
        ({"lower_thresholds": ["1"], "upper_thresholds": [2]}, "finite numbers"),
        ({"lower_thresholds": [True], "upper_thresholds": [2]}, "finite numbers"),
        ({"lower": [1], "upper": [2], "lower_thresholds": [1]}, "not both"),
        ({"lower": [1], "upper": [2], "names": {3: "x"}}, "not lower or upper values"),
        ({"lower": [1], "upper": [2], "names": {1: ""}}, "non-empty strings"),
        ({"lower": [1], "upper": [2], "names": {1: 5}}, "non-empty strings"),
        ({"lower": [1], "upper": [2], "names": {1: "x", 2: "x"}}, "names repeat"),
        ({"lower": [1], "upper": [2], "names": {1: "v>=2"}}, "names repeat"),
    ],
)
def test_biordinal_scale_rejects_bad_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        BiordinalScale("v", **arguments)


def test_biordinal_scale_survives_pickling_and_cloning():
    import pickle

    from sklearn.base import clone

    from conceptflow.preprocessing import ConceptualScaler

    data = pd.DataFrame({"v": [1, 2, 3, 4]})
    scaler = ConceptualScaler(
        scales=[BiordinalScale("v", levels=[1, 2, 3, 4], lower=[1], upper=[3, 4],
                               names={4: "v top"})],
        output="array",
    ).fit(data)
    copied = pickle.loads(pickle.dumps(scaler))
    np.testing.assert_array_equal(copied.transform(data), scaler.transform(data))
    refitted = clone(scaler).fit(data)
    np.testing.assert_array_equal(refitted.transform(data), scaler.transform(data))
    assert list(refitted.get_feature_names_out()) == ["v<=1", "v>=3", "v top"]


# ---------------------------------------------------------------------------
# ThresholdScale.from_quantiles
# ---------------------------------------------------------------------------


def test_quantile_thresholds_come_from_the_training_data():
    from conceptflow.preprocessing import ConceptualScaler

    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]})
    scale = ThresholdScale.from_quantiles("x", [0.75, 0.25, 0.5])
    scaler = ConceptualScaler(scales=[scale], output="dataframe").fit(train)

    expected = np.quantile(train["x"], [0.25, 0.5, 0.75]).tolist()
    assert scaler.scales_[0].thresholds == expected
    assert list(scaler.get_feature_names_out()) == [f"x>={t}" for t in expected]
    # The scale passed in is not changed by fitting.
    assert scale.thresholds is None
    assert scale.quantiles == [0.25, 0.5, 0.75]

    test = pd.DataFrame({"x": [0.0, 5.0, 100.0]})
    assert scaler.transform(test).values.tolist() == [
        [False, False, False], [True, True, False], [True, True, True],
    ]


def test_quantile_thresholds_skip_missing_values_and_keep_integers():
    from conceptflow.preprocessing import ConceptualScaler

    data = pd.DataFrame({"x": [1, None, 2, 3, "?", 4, 5]}, dtype=object)
    scaler = ConceptualScaler(
        scales=[ThresholdScale.from_quantiles("x", [0.5], mode="both")],
        output="dataframe",
        missing="false",
    ).fit(data)
    assert list(scaler.get_feature_names_out()) == ["x<=3", "x>=3"]

    nearest = ConceptualScaler(
        scales=[ThresholdScale.from_quantiles("x", [0.25], method="inverted_cdf")],
        missing="false",
    ).fit(data)
    assert list(nearest.get_feature_names_out()) == ["x>=2"]


def test_coinciding_quantile_thresholds_are_used_once_with_a_warning():
    from conceptflow.preprocessing import ConceptualScaler

    data = pd.DataFrame({"x": [2.0, 2.0, 2.0, 2.0, 9.0]})
    with pytest.warns(UserWarning, match="only 1 different threshold "):
        scaler = ConceptualScaler(
            scales=[ThresholdScale.from_quantiles("x", [0.25, 0.5])]
        ).fit(data)
    assert list(scaler.get_feature_names_out()) == ["x>=2.0"]


def test_quantile_scales_in_a_pipeline_survive_cloning_and_pickling():
    import pickle

    from sklearn.base import clone

    from conceptflow.preprocessing import ConceptualScaler

    data = pd.DataFrame({"x": [3, 1, 4, 1, 5, 9, 2, 6]})
    scaler = ConceptualScaler(
        scales=[ThresholdScale.from_quantiles("x", [1 / 3, 2 / 3], mode="le")]
    ).fit(data)
    copied = pickle.loads(pickle.dumps(scaler))
    np.testing.assert_array_equal(copied.transform(data), scaler.transform(data))
    refitted = clone(scaler).fit(data.iloc[:4])
    assert list(refitted.get_feature_names_out()) != list(scaler.get_feature_names_out())
    assert scaler.scales[0].thresholds is None


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"quantiles": []}, "non-empty"),
        ({"quantiles": None}, "non-empty"),
        ({"quantiles": [1.5]}, "between 0 and 1"),
        ({"quantiles": [-0.1]}, "between 0 and 1"),
        ({"quantiles": ["0.5"]}, "between 0 and 1"),
        ({"quantiles": [True]}, "between 0 and 1"),
        ({"quantiles": [0.5, 0.5]}, "unique"),
        ({"quantiles": [0.5], "method": "best"}, "quantile method"),
        ({"quantiles": [0.5], "mode": "gt"}, "mode"),
    ],
)
def test_from_quantiles_rejects_bad_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        ThresholdScale.from_quantiles("x", **arguments)


def test_quantile_thresholds_need_numbers():
    from conceptflow.preprocessing import ConceptualScaler

    scale = ThresholdScale.from_quantiles("x", [0.5])
    with pytest.raises(TypeError, match="not a number"):
        ConceptualScaler(scales=[scale]).fit(pd.DataFrame({"x": ["a", "b"]}))
    with pytest.raises(ValueError, match="no values"):
        ConceptualScaler(scales=[scale], missing="false").fit(
            pd.DataFrame({"x": [None, None]}, dtype=object)
        )
    with pytest.raises(ValueError, match="takes its thresholds from data"):
        scale.binary_attributes(None)
