"""Stock enrichment: model describes, local code verifies.

Run: python app.py  ->  http://127.0.0.1:8793
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import enrich  # noqa: E402
import ui  # noqa: E402
import weblab  # noqa: E402

REPO = "https://github.com/Irfandroid/ai-lab-stock-enrichment"


@lru_cache(maxsize=1)
def frame() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "nasdaq_sample.csv")


def intro() -> str:
    perf = enrich.returns(frame())
    last = frame().sort_values("month").groupby("ticker")["close"].last()
    rows = "".join(
        f'<tr><td class="mono">{ui.esc(ticker)}</td><td class="num">{last[ticker]:,.0f}</td>'
        f'<td class="num {"pos" if value >= 0 else "neg"}">{value:+.1%}</td></tr>'
        for ticker, value in perf.items())
    return f"""
    <div style="margin-bottom:18px">
      <table><thead><tr><th>Ticker</th><th class="num">Last close</th><th class="num">6M return</th></tr></thead>
      <tbody>{rows}</tbody></table>
      <p class="small" style="margin:10px 0 0">Synthetic sample, fixed seed. The model never sees prices, only returns.</p>
    </div>"""


def handler(values: dict) -> dict:
    provider = values.get("provider", "mock")
    result = enrich.enrich(frame(), provider)
    best = result["enrichment"]["best_performer"]
    rows = "".join(
        f'<tr><td class="mono">{ui.esc(item["ticker"])}</td><td>{ui.esc(item["sector"])}</td>'
        f'<td>{ui.esc(item["thesis"])}</td></tr>'
        for item in result["enrichment"]["insights"])
    html = f"""
      <p>{ui.badge("verified")} <b>{ui.esc(best)}</b> is the best performer at {result["returns"][best]:+.1%}.</p>
      <table style="margin-top:12px"><thead><tr><th>Ticker</th><th>Sector</th><th>Thesis</th></tr></thead>
      <tbody>{rows}</tbody></table>"""
    return {"result": html,
            "note": "The model must cover every ticker, match the computed best performer, and keep a positive return positive. A mismatch raises and nothing is written."}


app: FastAPI = weblab.build_app(
    number="03", level="Beginner", title="Stock enrichment",
    summary="Send six-month returns to an OpenAI-compatible model, get sector labels and a short thesis, then verify every claim against numbers computed locally.",
    stack=["OpenAI SDK", "Pydantic", "verification"],
    repo=REPO,
    fields=[{"name": "provider", "label": "Provider", "type": "select",
             "options": ["mock", "openai"], "value": "mock"}],
    handler=handler, intro=intro,
    evidence=[("Tickers", "10"), ("Best performer", "COST +71.6%"), ("Checks", "tickers · best · thesis"), ("Output", "Pydantic schema")],
    note="Mock runs offline. OpenAI requires OPENAI_API_KEY and sends the same prompt; the verification layer does not change.",
    action="Label sectors", port=8793,
)

if __name__ == "__main__":
    weblab.serve(app, 8793)
