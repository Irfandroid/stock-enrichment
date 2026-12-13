"""Six monthly closes for a small, clearly synthetic NASDAQ slice."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TICKERS = {
    "AAPL": ("Technology", 214.0),
    "MSFT": ("Technology", 402.0),
    "NVDA": ("Technology", 118.0),
    "AMZN": ("Consumer Discretionary", 178.0),
    "GOOGL": ("Communication Services", 164.0),
    "META": ("Communication Services", 486.0),
    "TSLA": ("Consumer Discretionary", 240.0),
    "AVGO": ("Technology", 168.0),
    "COST": ("Consumer Staples", 812.0),
    "NFLX": ("Communication Services", 628.0),
}
MONTHS = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]


def make(seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for ticker, (_, start) in TICKERS.items():
        drift = rng.normal(0.015, 0.035)
        closes = start * np.cumprod(1 + rng.normal(drift, 0.06, len(MONTHS)))
        for month, close in zip(MONTHS, closes):
            rows.append({"ticker": ticker, "month": month, "close": round(float(close), 2)})
    return pd.DataFrame(rows)


def main() -> None:
    path = Path(__file__).parent / "data/nasdaq_sample.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    make().to_csv(path, index=False)
    print(f"wrote {len(make())} rows to {path}")


if __name__ == "__main__":
    main()
