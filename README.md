# Stock enrichment

Structured LLM output for sectors and theses, with every number verified locally.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py          # http://127.0.0.1:8793
pytest -q
```

## What it shows

- Six-month returns computed from a checked-in sample.
- The model must cover every ticker exactly once.
- Best performer must match the locally computed maximum.
- A positive return cannot be described as a decline.

## Result

| Metric | Value |
|---|---|
| Tickers | 10 |
| Best performer | COST +71.6% |
| Offline provider | mock server |
| Schema | Pydantic |

Part of [AI Portfolio Lab](https://github.com/Irfandroid/ai-portfolio-lab). MIT licensed.
