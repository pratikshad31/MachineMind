"""Create a small stratified sample from the raw CSV."""
import argparse

from machinemind.config import RANDOM_SEED, SAMPLE_CSV, SAMPLE_DIR
from machinemind.data_io import TARGET, load_ai4i


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args()

    df = load_ai4i()

    if args.n <= 0 or args.n > len(df):
        raise ValueError("Sample size must be between 1 and dataset size.")

    sample = (
        df.groupby(TARGET, group_keys=False)
        .sample(frac=args.n / len(df), random_state=RANDOM_SEED)
        .sort_values("udi")
    )

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_CSV, index=False)

    print(
        f"Wrote {len(sample)} rows "
        f"({sample[TARGET].sum()} failures) to {SAMPLE_CSV}"
    )


if __name__ == "__main__":
    main()