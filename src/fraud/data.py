"""Load the raw PaySim CSV and write a typed, time-ordered Parquet file.

Why Parquet: the CSV is ~500 MB and takes seconds to parse; Parquet is columnar, typed and
compressed, so every later step (notebook, training, generator) reads it in a fraction of the time.

Why `tx_id` = original row number: PaySim has no transaction id. The raw file is sorted by `step`,
and the row order inside a step is the only ordering we have, so we keep it as a stable id and as
a tie-breaker. Offline replay and the online generator both use (step, tx_id) as the event order.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_PATH = Path("data/processed/paysim.parquet")

# Raw PaySim column -> snake_case name used everywhere else (matches fraud.schemas.Transaction).
COLUMNS = {
    "step": "step",
    "type": "type",
    "amount": "amount",
    "nameOrig": "name_orig",
    "oldbalanceOrg": "oldbalance_org",
    "newbalanceOrig": "newbalance_orig",
    "nameDest": "name_dest",
    "oldbalanceDest": "oldbalance_dest",
    "newbalanceDest": "newbalance_dest",
    "isFraud": "is_fraud",
    "isFlaggedFraud": "is_flagged_fraud",
}

DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def find_raw_csv(raw_dir: Path = RAW_DIR) -> Path:
    candidates = sorted(raw_dir.glob("*.csv"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"expected exactly one CSV in {raw_dir}, found {candidates}")
    return candidates[0]


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, add `tx_id`, and check the file is in time order."""
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"missing PaySim columns: {sorted(missing)}")
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)
    if not df["step"].is_monotonic_increasing:
        raise ValueError("PaySim rows are expected sorted by step")
    df.insert(0, "tx_id", pd.RangeIndex(len(df), name=None).astype("int64"))
    return df.reset_index(drop=True)


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=DTYPES)


def load_processed(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_PATH)
    args = parser.parse_args()

    src = find_raw_csv(args.raw_dir)
    df = tidy(load_raw(src))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False, compression="zstd")
    size_mb = args.out.stat().st_size / 1e6
    print(f"{src.name}: {len(df):,} rows -> {args.out} ({size_mb:.0f} MB)")


if __name__ == "__main__":
    main()
