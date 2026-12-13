"""Enrich a price table with sectors and a verified best performer.

The model may only describe; every number is computed locally, and its answer
is rejected if the tickers or the best performer disagree with the data.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from labkit.mock_openai import MockOpenAI

Sector = Literal["Technology", "Consumer Discretionary", "Communication Services", "Consumer Staples"]
SECTORS = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology", "AVGO": "Technology",
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "GOOGL": "Communication Services", "META": "Communication Services",
    "NFLX": "Communication Services", "COST": "Consumer Staples",
}


class Insight(BaseModel):
    ticker: str
    sector: Sector
    thesis: str = Field(min_length=20, max_length=240)


class Enrichment(BaseModel):
    insights: list[Insight]
    best_performer: str
    rationale: str = Field(min_length=10, max_length=300)


def returns(prices: pd.DataFrame) -> pd.Series:
    ordered = prices.sort_values(["ticker", "month"])
    first = ordered.groupby("ticker")["close"].first()
    last = ordered.groupby("ticker")["close"].last()
    return ((last / first) - 1).sort_values(ascending=False).round(4)


def prompt_for(perf: pd.Series) -> str:
    table = "\n".join(f"- {ticker}: {value:+.2%}" for ticker, value in perf.items())
    return (
        "You are given six-month total returns for a synthetic NASDAQ sample.\n"
        f"{table}\n"
        "Return JSON only: insights (ticker, sector, one-sentence thesis grounded in the return), "
        "best_performer (ticker), rationale. Do not invent prices or tickers."
    )


def fixture_payload(perf: pd.Series) -> dict:
    return {
        "insights": [
            {
                "ticker": ticker,
                "sector": SECTORS[ticker],
                "thesis": (
                    f"{ticker} moved {value:+.2%} over the six-month window; "
                    "the note describes direction, not a forecast."
                ),
            }
            for ticker, value in perf.items()
        ],
        "best_performer": perf.index[0],
        "rationale": f"{perf.index[0]} has the highest computed six-month return at {perf.iloc[0]:+.2%}.",
    }


def call_model(prompt: str, provider: str, base_url: str | None = None) -> str:
    client = OpenAI(
        base_url=base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.environ.get("OPENAI_API_KEY", "labkit-test-key"),
        timeout=20,
    )
    response = client.chat.completions.create(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": "You return strict JSON for a data pipeline."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return response.choices[0].message.content or "{}"


def verify(enrichment: Enrichment, perf: pd.Series) -> None:
    tickers = [insight.ticker for insight in enrichment.insights]
    if sorted(tickers) != sorted(perf.index) or len(set(tickers)) != len(tickers):
        raise ValueError(f"model covered {sorted(tickers)}, expected {sorted(perf.index)}")
    expected = perf.index[0]
    if enrichment.best_performer != expected:
        raise ValueError(f"model named {enrichment.best_performer}; data says {expected}")
    for insight in enrichment.insights:
        move = perf[insight.ticker]
        if move > 0 and "down" in insight.thesis.lower():
            raise ValueError(f"contradictory thesis for {insight.ticker}")


def enrich(prices: pd.DataFrame, provider: str = "mock") -> dict:
    perf = returns(prices)
    prompt = prompt_for(perf)
    if provider == "mock":
        with MockOpenAI(scenario={"json": fixture_payload(perf)}) as mock:
            raw = call_model(prompt, provider, mock.base_url)
    else:
        raw = call_model(prompt, provider)
    try:
        parsed = Enrichment.model_validate_json(raw)
    except ValidationError as exc:
        raise ValueError(f"model output failed schema: {exc}") from exc
    verify(parsed, perf)
    return {
        "provider": provider,
        "returns": {ticker: float(value) for ticker, value in perf.items()},
        "enrichment": parsed.model_dump(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/nasdaq_sample.csv")
    parser.add_argument("--provider", choices=["mock", "openai"], default="mock")
    parser.add_argument("--out", default="reports/enrichment.json")
    args = parser.parse_args()
    result = enrich(pd.read_csv(args.data), args.provider)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"best performer: {result['enrichment']['best_performer']} "
          f"({result['returns'][result['enrichment']['best_performer']]:+.2%})")


if __name__ == "__main__":
    main()
