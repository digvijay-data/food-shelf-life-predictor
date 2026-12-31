"""Batch prediction from the command line.

python -m shelflife.cli data/sample_batches.csv -o predictions.csv
"""

from __future__ import annotations

import argparse

import pandas as pd

from .predictor import DEFAULT_MODEL_PATH, ShelfLifePredictor


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Predict shelf life for a CSV of batches.")
    parser.add_argument("input_csv")
    parser.add_argument("-o", "--output", default=None, help="where to write predictions (default: print)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args(argv)

    df = pd.read_csv(args.input_csv)
    predictor = ShelfLifePredictor(args.model)
    df = predictor.score_batches(df)

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"Wrote {len(df)} predictions to {args.output}")
    else:
        print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
