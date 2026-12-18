# SpaceX Falcon 9 landing project

This project analyzes first-stage landing outcomes in `spacex_launch_geo.csv`. It found that the original labels mixed failures with launches where no landing was attempted. The corrected analysis barely beats an always-success baseline on a very small dataset and has no demonstrated predictive skill; do not describe it as a working landing predictor on a resume. Non-attempts and ocean-controlled outcomes are excluded from the binary model. The cleaned label is attempted landings only (30 rows). The raw CSV is preserved as `spacex_launch_geo_raw.csv`; labels are derived in code from normalized `Landing Outcome` text.

## Setup

Python 3.13 is supported. Create or activate the project environment and install dependencies:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the dashboard from this folder:

```sh
python dcc.py
```

The app prints its URL and selects an available port from 8050 to 8099. The first startup runs repeated nested cross-validation; repeated calls in the same process reuse results until the CSV changes.

EDA, Folium, SQL, the ML notebook, and dashboard use the same checked-in CSV and attempted-landing label. The API and Wikipedia notebooks remain standalone collection exercises; their outputs are not fed into the model. The Wikipedia notebook saves its date-filtered output to `spacex_web_scraped.csv`.

## Handoff and live-source validation

The cleaned label is attempted landings only (30 rows). The original `class` field remains in the raw CSV and in legacy instructional cells; code derives the analysis label from normalized `Landing Outcome`. Commit or checkpoint the current project before the next AI edits it.

The Wikipedia notebook was run against the archived page over the network and successfully parsed 121 launch rows; applying the project cutoff retained 56 rows and writes `spacex_web_scraped.csv`. This verifies the scrape method against that archived snapshot, not current Wikipedia coverage.

The SpaceX API notebook was also retried over the network. The course API snapshot returned HTTP 200, but the live `api.spacexdata.com` endpoints timed out or returned HTTP 522. The notebook completed using the saved CSV fallback. It demonstrates the API collection method, but live SpaceX API collection is not verified; the project analysis runs from the saved CSV. Do not claim live API collection on a resume.

The model barely beats the always-success baseline on 30 attempted landings; the chronological test has six samples. It has no demonstrated predictive skill and should not be described as a working landing predictor on a resume.
