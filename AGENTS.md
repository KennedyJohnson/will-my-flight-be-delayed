# Will My Flight Be Delayed?

Static Pages site (`docs/`) giving P(arrival 15+ min late, or cancelled/diverted) for a US domestic flight. Python pipeline trains LightGBM; trees exported to JSON and evaluated in the browser. No backend.

## Commands
- Setup: `cd ~/Documents/Github/will-my-flight-be-delayed && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` (Python 3.14 locally, 3.15 in CI)
- Checks (also CI): `cd ~/Documents/Github/will-my-flight-be-delayed && bash scripts/check.sh` — py_compile, JS syntax, calibration/parity, schema checks, committed export validation and README table check.
- Preview: `cd ~/Documents/Github/will-my-flight-be-delayed && python3 -m http.server 8000 -d docs`, look up a flight, then `mobile-check http://localhost:8000`
- Tests: `.venv/bin/python pipeline/test_calibration.py` (calibration map + browser/Python parity on model.json; the node part is skipped when node is missing) and `.venv/bin/python pipeline/test_validate.py` (schema checks, good + corrupt fixtures). Quick checks: `.venv/bin/python -m py_compile pipeline/*.py` and `for f in docs/js/*.js; do node --check $f; done`. Check a committed export without retraining: `.venv/bin/python pipeline/validate.py docs/data`.
- Fast pipeline run: `cd pipeline && SMOKE=1 WX_SRC=weather_fc ../.venv/bin/python train.py` (needs `raw/`, ~1 GB from `00_download.py`/`01_load.py`/`02_weather.py --forecast`; skip for UI-only changes)
- Deploy: push to main. Full retrain (2-4 h, lots of RAM) belongs to `retrain.yml`; don't run it unless asked.

## Rules
- Pipeline order (from `pipeline/`, `WX_SRC=weather_fc`): `scorecard.py` BEFORE `train.py` (it scores the published model), then `check_metrics.py` (gate: fails if AUC drops >0.02), then `export.py`. See `retrain.yml`.
- Committed by bots: `docs/data/**`, `report/**` (weekly `retrain.yml`). `git pull --rebase` first; regenerate, never hand-edit.
- Edit together: README evaluation table ← `report/metrics.json` (`python scripts/check_docs.py` fails on drift; CI runs it). `docs/js/model.js` ↔ the Python port in `pipeline/scorecard.py` (including the calibration map, `pipeline/calibration.py`); feature rules in `pipeline/features.py` (e.g. `holidays_for()`) ↔ browser copies in `docs/js/app.js`.
- Bump `css/style.css?v=N` in `docs/index.html` when changing CSS.
- External services the site calls: Cloudflare Worker in `worker/` (`LIVE_URL` in `app.js`; today's route via AeroDataBox, deployed by Cloudflare Workers Builds) and `flight-position` repo's Vercel API (`POS_API`, live position + FAA alerts). Site must still work if either fails.
- Secrets: `RAPIDAPI_KEY` is a Cloudflare Worker secret (dashboard only). The pipeline needs no keys.
- `00_download.py` needs a browser User-Agent for the FAA registry (503 otherwise).

Done when: `bash scripts/check.sh` passes, a sample flight predicts with no console errors, `mobile-check` passes, and `check_metrics.py` passes after any retrain.

## When a check fails (source schema change, broken export)
- **Nothing half-updated is live.** `pipeline/export.py` writes `docs/data.new/`, runs `validate.check_export()` and only then swaps entries into `docs/data/` (`pipeline/atomic.py`). A failed export leaves the last published model and site serving.
- **Check order:** (1) `01_load.py` → `validate.check_bts_zip()` — a renamed BTS column fails as `2026_08.zip: missing column(s) ['ArrDel15']`; (2) `02_weather.py` → `validate.check_weather()` / `check_airports()` — an Open-Meteo or OurAirports field change names the missing field; (3) `01_load.py` → `check_flights()` — the combined table's rows/date range/dtypes; (4) `export.py` → `check_export()` — `model.json` features vs `features.py` minus `metrics.dropped`, tree shape, non-finite values, probabilities outside [0,1], a `model.bin` that does not decode or disagrees with `model.json`, missing `stats.json`/schedule/airport keys.
- **Fix the mapping:** expected columns live in `pipeline/validate.py` (`BTS_REQUIRED`, `AIRPORT_REQUIRED`, `FLIGHT_REQUIRED`, `WX_REQUIRED`) and the loaders. Update both plus `features.py` if a source field is genuinely added; then rerun the retrain with `force`.
- **Rollback:** `git revert <data commit>` (retrain commits touch `docs/data/` and `report/`), or re-run the last green "Monthly retrain" run from Actions. Never hand-edit `docs/data/`.
- **Dependency drift:** CI installs `requirements.lock.txt` and runs weekly (Mondays). Dependabot is monthly with semver-major ignored; a major bump is a reviewed change.

