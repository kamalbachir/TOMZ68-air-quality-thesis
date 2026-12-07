# Air Quality Prediction and Its Impact on Outdoor Sports: A Machine Learning Approach

Thesis notebook and web application of M. Kamal Bachir (Neptun TOMZ68), University of Pécs.

PM2.5 data from one OpenAQ sensor in Riyadh (location 3185012) is used to build and compare forecasting models, an early-warning rule and a web application that shows the air quality class, the warning and a 1 to 24 hour forecast.

**Web application (no download needed):** https://riyadh-air-quality-forecast.vercel.app

## What is in this repository

| Path | Content |
|---|---|
| `TOMZ68_Work_v1.ipynb` | The thesis notebook with all outputs saved. Section 13 covers the live forecast, the early-warning rule and the web application. |
| `live/airq_live.py` | Functions shared by the notebook and the application: data loading, features, the three models, scoring, early-warning rule. |
| `live/app/server.py` | The web application as a local server (Python standard library only). |
| `public/index.html` | The page of the web application. |
| `api/`, `hosted/`, `vercel.json` | The hosted version on Vercel. |
| `data/`, `models/` | Pre-computed peak days and pre-trained models used by the hosted version (written by `hosted/precompute.py`). |
| `DataSets/` | Hourly sensor data of Riyadh (October 2024 to December 2025, as one combined file and as the raw daily OpenAQ files) and the Dubai files used in Section 14. |
| `live/cache/` | Daily OpenAQ files for 2026 (public OpenAQ archive), used as the test data in Section 13. |
| `live/app/screens/` | Screenshots of the application used in the notebook. |

## Read the notebook

GitHub shows `TOMZ68_Work_v1.ipynb` with its saved outputs, so it can be read without running anything. The links in the table of contents at the top jump to each section.

## Run the notebook

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-notebook.txt
jupyter lab
```

Open `TOMZ68_Work_v1.ipynb` from the repository folder (the notebook uses paths such as `DataSets/` and `live/`) and run all cells.

Section 13.4 uses the live OpenAQ API when a key is set (see `live/.env.example`) and the public archive otherwise. Section 15 is optional: it needs an OpenAI key in a `.env` file, and without one its cells are skipped and the saved output stays.

## Run the web application locally

```bash
pip install numpy pandas scipy scikit-learn xgboost
python live/app/server.py
```

Open http://localhost:8765. The Forecast path uses the newest sensor reading. With a free OpenAQ key the reading is live (copy `live/.env.example` to `live/.env` and put the key in it); without a key the public archive is used, which is about three days behind, and the page says so. Past data trains the three models on data recorded before the chosen hour (about 20 seconds the first time).

## Hosted version

The hosted version runs the same code as the local one, with three differences, because a Vercel function has one CPU and 300 seconds per request:

- The six peak days are pre-computed, with all three models trained only on data before each hour.
- The Forecast uses models trained ahead of time (the page shows the training date).
- For any other past date, Linear Regression and XGBoost are trained on request. The Random Forest is not available there.

`python hosted/precompute.py` rebuilds the pre-computed files and models before a new deployment.

## Models and classes

- **Models:** Linear Regression, tuned XGBoost (150 trees, depth 2) and tuned Random Forest (300 trees, depth 6). One model per forecast hour (1 to 24), all on the same 23 features.
- **Classes:** the limits 35.4 and 125.4 µg/m³ are US EPA 2024 PM2.5 breakpoints. SAFE, CAUTION and UNSAFE are this project's grouping of the EPA bands (SAFE = Good and Moderate, CAUTION = Unhealthy for Sensitive Groups and Unhealthy, UNSAFE = Very Unhealthy and Hazardous).
- **Early alert:** the level 24.8 (70% of 35.4) is this project's own rule, not an EPA value. It is described and tested in Section 13.3 of the notebook.
- **Limits:** the forecast follows the current level but does not predict the top of a peak. The tuned XGBoost and Random Forest never predicted an UNSAFE hour in 2026. The early-warning rule, not the forecast, covers that case (Sections 13.1 and 13.3).

## Data source

Sensor data: [OpenAQ](https://openaq.org), location 3185012, Riyadh.
