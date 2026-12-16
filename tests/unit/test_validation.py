
import numpy as np
import pandas as pd

from machinemind.tools.validation import validate_sensor_frame


def frame(n=5):
    return pd.DataFrame({
        "type": ["L", "M", "H", "L", "M"][:n],
        "air_temp_k": 300.0,
        "process_temp_k": 310.0,
        "rot_speed_rpm": 1500,
        "torque_nm": 40.0,
        "tool_wear_min": 100
    })


def test_valid_frame_ok_and_drops_extra_columns():
    df = frame().assign(machine_failure=1, twf=1)
    r = validate_sensor_frame(df)

    assert r.ok
    assert "machine_failure" not in r.clean.columns
    assert "twf" not in r.clean.columns


def test_original_ai4i_headers_are_accepted():
    raw = frame().rename(columns={
        "type": "Type",
        "air_temp_k": "Air temperature [K]",
        "process_temp_k": "Process temperature [K]",
        "rot_speed_rpm": "Rotational speed [rpm]",
        "torque_nm": "Torque [Nm]",
        "tool_wear_min": "Tool wear [min]"
    })

    assert validate_sensor_frame(raw).ok


def test_missing_column_empty_and_too_many_rows():
    assert (
        "Missing required columns"
        in validate_sensor_frame(
            frame().drop(columns=["torque_nm"])
        ).errors[0]
    )

    assert not validate_sensor_frame(frame().iloc[0:0]).ok
    assert not validate_sensor_frame(frame(), max_rows=3).ok


def test_non_numeric_nan_range_and_type_errors():
    df = frame()

    df["torque_nm"] = df["torque_nm"].astype(object)
    df.loc[0, "torque_nm"] = "abc"
    df.loc[1, "air_temp_k"] = 27.0
    df.loc[2, "rot_speed_rpm"] = np.nan
    df.loc[3, "type"] = "Z"

    errors = " ".join(validate_sensor_frame(df).errors)

    for needle in (
        "torque_nm",
        "air_temp_k",
        "rot_speed_rpm",
        "type"
    ):
        assert needle in errors
