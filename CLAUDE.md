# Chart analyzer

Statistical study of what one crypto pair's price does after breaking the previous day's high or low. Reads local CSVs in `data/`, configured by `config/analyzer_config.yaml`. Analysis only; no trading. Coding conventions are in `.cursorrules`.

## Test

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python -m unittest discover -s tests
```

Run it from the repo root. `tests/run_tests.py` fails with `No module named 'src'` because `src/analyzer.py` imports `src.data_loader`; use the command above until the imports are made consistent.

## Things the code does not show

- `data/BTCUSDT_1m.csv` is about 32 MB and committed; do not rewrite or reformat it in a commit.
- Reports go to `reports/`, which is gitignored.
