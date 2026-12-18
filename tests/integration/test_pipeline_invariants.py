
import numpy as np
import pytest

from machinemind.agent.run import run_investigation
from machinemind.data_io import MODE_FLAGS, TARGET
from machinemind.ml.features import INPUT_COLUMNS
from machinemind.ml.split import load_split
from machinemind.tools import (
    Resources,
    predict_machine_failure,
    validate_sensor_frame,
)


@pytest.fixture(scope="module")
def res():
    try:
        return Resources()
    except FileNotFoundError as exc:
        pytest.skip(f"artefacts missing: {exc}")


@pytest.fixture(scope="module")
def val():
    return load_split("val").sample(
        150, random_state=1
    ).reset_index(drop=True)


def scores(df, res):
    v = validate_sensor_frame(df)
    assert v.ok, v.errors

    return predict_machine_failure(
        v.clean, res
    )["risk_probability"].to_numpy()


def test_labels_failure_flags_and_ids_cannot_influence_scores(res, val):
    flipped = val.copy()
    flipped[TARGET] = 1 - flipped[TARGET]

    for f in MODE_FLAGS:
        flipped[f] = 1 - flipped[f]

    flipped["udi"] = flipped["udi"] + 5
    flipped["product_id"] = "X" + flipped["product_id"].astype(str)

    base = scores(val, res)
    flipped_scores = scores(flipped, res)
    input_only_scores = scores(val[INPUT_COLUMNS], res)

    print(
        "Max difference after flipping labels/flags/IDs:",
        np.max(np.abs(base - flipped_scores))
    )
    print(
        "Max difference after selecting input columns:",
        np.max(np.abs(base - input_only_scores))
    )

    assert np.allclose(
    base, flipped_scores, rtol=1e-12, atol=1e-12
)
    assert np.allclose(
    base, input_only_scores, rtol=1e-12, atol=1e-12
)
def test_scores_do_not_depend_on_batch_composition_or_order(res, val):
    full = scores(val, res)

    perm = np.random.default_rng(0).permutation(len(val))

    assert np.allclose(
        scores(val.iloc[perm].reset_index(drop=True), res),
        full[perm]
    )

    for i in (0, 7, 42):
        assert np.allclose(
            scores(val.iloc[[i]].reset_index(drop=True), res)[0],
            full[i]
        )


def test_template_investigation_is_deterministic(res, val):
    row = val.iloc[[0]]

    a = run_investigation(row, res)["report"]

    if type(res.explainer).__name__ == "KernelExplainer":
        pytest.skip(
            "KernelExplainer is sampling-based, so SHAP values are not bit-stable"
        )

    b = run_investigation(row, res)["report"]

    for r in (a, b):
        r["machine"].pop("analysed_at_utc")

    assert a == b
