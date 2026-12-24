# Will My Flight Be Delayed?

Enter a US domestic flight number and date to get the chance it arrives 15+ minutes late (or is cancelled/diverted), with a route map, live weather and what's driving the estimate.

**Live site:** https://kennedyjohnson.github.io/will-my-flight-be-delayed/

[![Checking a flight number and seeing the chance it arrives late, its live position and what drives the estimate](media/demo.gif)](https://kennedyjohnson.github.io/will-my-flight-be-delayed/)

Full-quality video: [media/demo.mp4](media/demo.mp4).

## How it works

- **Data:** 14M flights from the BTS Reporting Carrier On-Time Performance data (Oct 2024 – Sep 2026, 24 months), hourly forecast weather at each airport from Open-Meteo's Historical Forecast API (what the forecast said at the time, matching what the site shows), and aircraft type/age from the FAA registry.
- **Features:** historical delay rates for the airline, airports, route, flight number, aircraft type and inbound airport; time of day, day of week, month, days to a major holiday; airport congestion; the plane's leg of the day and turnaround; regional vs mainline; weather at both ends.
- **Model:** LightGBM, with weather withheld from 15% of training rows so it still works beyond the 16-day forecast window. SHAP drops features that don't help. A monotone calibration map fitted on the validation window ships with the trees, so the percentages shown match the rate flights actually saw. The deployed model is refit on all 24 months and runs entirely in the browser (`docs/js/model.js`).
- **Live scorecard:** when BTS releases a new month, [`pipeline/scorecard.py`](pipeline/scorecard.py) scores the model the site was actually serving on flights it never saw ([`docs/data/scorecard.json`](docs/data/scorecard.json), shown under "How it works" on the site).

Evaluation (trained through July 2026, tested on Aug–Sep 2026):

| Predictor | AUC | Brier |
|---|---|---|
| National average | 0.500 | 0.195 |
| Airline's historical rate | 0.547 | 0.194 |
| Flight number's historical rate | 0.624 | 0.187 |
| Model, no weather | 0.696 | 0.178 |
| **Model, with weather** | **0.740** | **0.167** |

![SHAP importance](docs/img/shap_bar.png)

**Limitations:** schedules come from flights operated in the 8 weeks before the latest BTS release, so new or changed flights may be missing. It can't see day-of issues like ATC ground stops, crew or mechanical problems.

## Run it locally

```bash
python3 -m http.server 8000 -d docs          # the site, using the committed model

pip install -r requirements.txt              # full retrain (~1 GB download, 2-4 h)
python pipeline/00_download.py && python pipeline/01_load.py && python pipeline/02_weather.py --forecast
cd pipeline && export WX_SRC=weather_fc && python scorecard.py && python train.py && python check_metrics.py && python export.py
```

## Methods and sources

- **Model:** LightGBM gradient-boosted trees — Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017 ([paper](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)).
- **Feature selection:** SHAP — Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions*, NeurIPS 2017 ([arXiv:1705.07874](https://arxiv.org/abs/1705.07874)), via `shap.TreeExplainer` in [pipeline/train.py](pipeline/train.py).
- **Calibration:** the map is fitted on holdout predictions by choosing, with 5-fold cross-validated log loss, between beta calibration (Kull, Silva Filho & Flach, *Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers*, AISTATS 2017, [paper](https://proceedings.mlr.press/v54/kull17a.html)) and weighted pool-adjacent-violators isotonic regression (the PAVA algorithm from Barlow, Bartholomew, Bremner & Brunk, *Statistical Inference under Order Restrictions*, 1972). Both are hand-written in [pipeline/calibration.py](pipeline/calibration.py), not scikit-learn's calibrators.
- **Libraries:** pandas, LightGBM, shap, scikit-learn, matplotlib for training; plain JavaScript, Leaflet and MapLibre GL in the browser (MapLibre is fetched lazily for the OpenFreeMap basemap).

**Similar tools:** [FlightAware](https://www.flightaware.com/live/airport/delays) and [FlightStats](https://www.flightstats.com/v2/) airport delay statistics, and [Flighty](https://flighty.com/) for live status and alerts. Those report how flights are running now or how an airport has been doing; this predicts one flight number's chance of being late, from a model that runs in the browser.

## Data sources

| Source | Used for |
|---|---|
| [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD) | Every domestic flight: delays, cancellations, diversions, schedules and aircraft |
| [Open-Meteo Historical Forecast API](https://open-meteo.com/) ([CC BY 4.0](https://open-meteo.com/en/license)) | Hourly weather at both airports, as forecast at the time |
| [FAA Releasable Aircraft Database](https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download) | Aircraft type, age and size |
| [OurAirports](https://ourairports.com/data/) (public domain) | Airport coordinates (for weather), names, cities and regions |
| [adsb.fi](https://adsb.fi) open data ([personal, non-commercial use](https://github.com/adsbfi/opendata)) | Live aircraft positions, plus the aircraft model and operator shown under the map |
| [adsb.lol](https://adsb.lol) ([ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)) | Fallback for live positions when adsb.fi has no coverage |
| [FAA National Airspace System status](https://nasstatus.faa.gov/) | Live airport delays, ground stops, ground delay programs, closures and deicing, with expected end times and extension chances |
| [OpenFreeMap](https://openfreemap.org/) with [OpenMapTiles](https://openmaptiles.org/) and [OpenStreetMap](https://www.openstreetmap.org/copyright) | Map tiles (vector, no API key), drawn by MapLibre GL |

The live-position feeds and FAA status feeds are read through [flight-position](https://github.com/KennedyJohnson/flight-position), a small Vercel function, because the feeds don't allow browser or Cloudflare Worker requests.

Code: MIT.
