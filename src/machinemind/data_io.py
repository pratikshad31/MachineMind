"""Loading the AI4I 2020 CSV with clean, code-friendly column names."""
from pathlib import Path
import pandas as pd

from machinemind.config import RAW_CSV

COLUMN_MAP = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rot_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}

MODE_FLAGS = ["twf", "hdf", "pwf", "osf", "rnf"]
IDENTIFIERS = ["udi", "product_id"]
TARGET = "machine_failure"

SENSOR_FEATURES = [
    "air_temp_k",
    "process_temp_k",
    "rot_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw columns to snake_case."""
    missing = set(COLUMN_MAP) - set(df.columns)

    if missing:
        raise ValueError(
            f"Unexpected schema, missing columns: {sorted(missing)}"
        )

    return df.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())]


def load_ai4i(path: Path | str = RAW_CSV) -> pd.DataFrame:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/download_data.py"
        )

    return rename_columns(pd.read_csv(path))