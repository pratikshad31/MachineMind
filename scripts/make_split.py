"""Create data/processed/{train,val,test}.csv and reports/phase2_split.json."""
import json

import sklearn

from machinemind.config import PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR
from machinemind.data_io import TARGET, load_ai4i
from machinemind.ml.split import make_splits


def main() -> None:
    df = load_ai4i()
    train, val, test = make_splits(df)

    ids = [set(s.udi) for s in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "splits overlap"
    assert sum(len(s) for s in (train, val, test)) == len(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    meta = {"seed": RANDOM_SEED, "sklearn_version": sklearn.__version__, "splits": {}}
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        meta["splits"][name] = {
            "rows": len(part), "failures": int(part[TARGET].sum()),
            "failure_rate": round(float(part[TARGET].mean()), 5),
        }
        print(name, meta["splits"][name])
    (REPORTS_DIR / "phase2_split.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()