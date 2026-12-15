"""Offline feature table: replay the whole PaySim stream through `fraud.features`.

Output: one row per transaction with the features, plus the columns training needs (label, split
key, amount for the cost function, raw balances for the "with balances" model variant).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.data import PROCESSED_PATH
from fraud.features import FEATURE_NAMES, replay

FEATURES_PATH = Path("data/processed/features.parquet")
STREAM_COLUMNS = ["tx_id", "step", "type", "amount", "name_orig", "name_dest"]
PASSTHROUGH = [
    "tx_id",
    "step",
    "type",
    "amount",
    "oldbalance_org",
    "newbalance_orig",
    "oldbalance_dest",
    "newbalance_dest",
    "is_fraud",
]


def build(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["step", "tx_id"], kind="stable").reset_index(drop=True)
    stream = df[STREAM_COLUMNS].astype({"type": str}).itertuples(index=False)
    # Write each row straight into a preallocated float32 matrix: collecting 6M feature dicts
    # first would need several GB of RAM (about 1 KB per Python dict).
    values = np.empty((len(df), len(FEATURE_NAMES)), dtype=np.float32)
    for i, feats in enumerate(replay(stream)):
        values[i] = tuple(feats.values())  # dict order is FEATURE_NAMES order (see compute)
    features = pd.DataFrame(values, columns=list(FEATURE_NAMES))
    return pd.concat([df[PASSTHROUGH], features], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--out", type=Path, default=FEATURES_PATH)
    args = parser.parse_args()

    start = time.perf_counter()
    table = build(pd.read_parquet(args.src))
    elapsed = time.perf_counter() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out, index=False, compression="zstd")
    rate = len(table) / elapsed
    print(
        f"{len(table):,} transactions replayed in {elapsed:.0f} s ({rate:,.0f} tx/s) -> {args.out}"
    )


if __name__ == "__main__":
    main()
