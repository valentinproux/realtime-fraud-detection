# Real-time fraud detection

Streaming fraud-scoring service: transactions flow through Redpanda, features are computed on the fly in Redis,
and a FastAPI service scores each payment in milliseconds, with drift monitoring and automated retraining.

Work in progress.

## Quick start

Requirements: Docker, [uv](https://docs.astral.sh/uv/), `make`.

```bash
make install   # Python env from uv.lock
make data      # PaySim from Kaggle (needs a configured kaggle client) -> data/processed/paysim.parquet
make notebook  # run notebooks/01_eda.ipynb, refresh results/eda_summary.json
make up        # Redpanda (Kafka API on localhost:19092), Redis, Redpanda Console on http://localhost:8080
make check     # ruff + pytest
make down      # stop and wipe volumes
```
