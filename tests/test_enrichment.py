import json
from pathlib import Path

import pandas as pd
import pytest

from enrich import Enrichment, enrich, fixture_payload, returns


@pytest.fixture(scope="module")
def frame():
    return pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "nasdaq_sample.csv")


def test_offline_enrichment_verifies_every_number(frame):
    result = enrich(frame, provider="mock")
    best = result["enrichment"]["best_performer"]
    assert best == returns(frame).index[0]
    assert len(result["enrichment"]["insights"]) == frame["ticker"].nunique()
    assert result["returns"][best] == max(result["returns"].values())


def test_tampered_best_performer_is_rejected(frame, monkeypatch):
    perf = returns(frame)
    payload = fixture_payload(perf)
    payload["best_performer"] = perf.index[-1]  # the worst performer
    monkeypatch.setattr("enrich.fixture_payload", lambda _: payload)
    with pytest.raises(ValueError, match="data says"):
        enrich(frame, provider="mock")


def test_schema_rejects_unknown_sector():
    with pytest.raises(Exception):
        Enrichment.model_validate({
            "insights": [{"ticker": "AAPL", "sector": "Magic", "thesis": "x" * 30}],
            "best_performer": "AAPL",
            "rationale": "because",
        })


def test_prompt_contains_no_prices(frame):
    from enrich import prompt_for

    prompt = prompt_for(returns(frame))
    assert "+" in prompt and "%" in prompt
    assert "close" not in prompt.lower()
