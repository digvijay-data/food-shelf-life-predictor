# 🥛 Food Quality & Shelf-Life Predictor

**Predict how many days a food batch stays acceptable from its storage conditions or its temperature-logger file, hold it when it got too warm to be safe, and get quantified advice to make it last longer.**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://food-shelf-life-predictor.streamlit.app)
[![CI](https://github.com/digvijay-data/food-shelf-life-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/digvijay-data/food-shelf-life-predictor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-gradient%20boosting-orange)
![Streamlit](https://img.shields.io/badge/demo-Streamlit-ff4b4b)
![License](https://img.shields.io/badge/license-MIT-green)

Built by a **Food Technologist turned data scientist**: the model combines gradient boosting with
predictive-microbiology domain knowledge (Ratkowsky temperature model, gamma-concept hurdles) across
**12 Indian and global food products**, from paneer and dahi to raw chicken, idli batter and orange juice.

**[▶ Live demo](https://food-shelf-life-predictor.streamlit.app)** ·
[Problem](#problem) ·
[Solution](#solution) ·
[Tech stack](#tech-stack) ·
[Results](#results) ·
[Screenshots](#screenshots) ·
[Run it](#run-it)

![Demo](docs/screenshots/demo.gif)

*Raw chicken with a growing cold-chain break: the shelf life drops and, once the food has been warm
for more than 4 hours, the batch goes on a Safety Hold however fresh it still looks. Then a real
temperature-logger trace.*

## 📌 Project summary

| | |
|---|---|
| **Business problem** | A printed "best before" date assumes ideal storage. Real cold chains break, so good food is wasted and spoiled food gets sold. |
| **Solution** | An ML model that predicts the *actual* shelf life of each batch from its storage conditions and lab values, plus a food-safety hold, a status call and ranked, quantified fixes. |
| **Tech used** | Python, pandas, NumPy, scikit-learn (gradient boosting), predictive-microbiology models, Streamlit, Plotly, Matplotlib, pytest, GitHub Actions |
| **Final output** | A Streamlit web app (single-batch prediction with a 90 % range, temperature-logger upload, what-if curve, advice, CSV batch scoring), a CLI, a Python API and an evaluation report |
| **Results** | On simulated batches: R² 0.963, MAE 1.0 day, 87 % correct status calls. On 230 measured growth rates: the underlying growth equations reach R² 0.84 |
| **Run it** | `make install && make app`, or open the [live demo](https://food-shelf-life-predictor.streamlit.app) |

---

<a id="results"></a>

## ✨ Results at a glance

**On 2,400 held-out simulated batches** (how well the model learns the simulator, not field accuracy):

| Metric | Value |
|---|---|
| **R²** | **0.963** |
| **Mean absolute error** | **1.00 day** |
| Mean absolute % error | 11.9 % |
| Predictions within ±20 % of actual | 85.7 % |
| Fresh / Consume Soon / Spoiled accuracy | 87.3 % (macro-F1 0.87) |
| Error reduction vs the product's median shelf life | **82.6 %** |
| MAE of a fixed label (each product's reference shelf life) | 6.58 days, against 1.00 for the model |
| Same comparison, only batches stored at 8 °C or below | 6.35 days against 1.32 |
| 90 % prediction range | about ×/÷ 1.27, holds for 90.7 % of batches |

> The data include ~10 % batch-to-batch noise by design, so ~8 % MAPE is the best any model can do.
> The model is within a few points of that floor.

**Against real, public data** (`make checks` downloads the data and rewrites
[`reports/real_data_checks.json`](reports/real_data_checks.json)):

| Check | Result |
|---|---|
| Growth equations on 230 measured *E. coli* growth rates (Ross et al. 2003), 10-fold cross-validated | R² **0.84**, median error 15 % |
| Predictions vs USDA FoodKeeper storage times, 8 products | Inside the range for cooked rice, curd and spinach. **Longer for raw chicken, mutton and fish.** Shorter for paneer and bread |
| 24 h temperature logs of two real household fridges (Jofré et al. 2019) | They average 6.8 °C, so milk life is used up about 1.8× as fast as at 4 °C |

The FoodKeeper row matters most: the model predicts 7.0 days for chilled raw chicken where the USDA
advises 1 to 2. The model estimates *spoilage* from a clean processing plant; USDA advice covers *safety* in a home
kitchen. The app shows the USDA figure next to the prediction and tells the user to follow the shorter one.

<img src="reports/figures/real_growth_rates.png" width="420" alt="Growth equations against measured growth rates">

<a id="problem"></a>

## 🧩 The business problem

Food businesses print a single "best before" date assuming ideal storage. Reality is messier:
a 6-hour cold-chain break, a warm retail chiller or a switch from MAP to an air pack can halve
the real shelf life. The result is **food waste** (good stock thrown away) and **food-safety risk**
(spoiled stock sold).

This tool answers four questions for any batch:

1. **How long will it last** under *these* conditions? → predicted shelf life (days) with a 90 % range
2. **Did it stay cold enough to be safe?** → a Safety Hold based on hours above 8 °C
3. **Can I still sell it?** → Fresh / Consume Soon / Spoiled, given days already in storage
4. **How do I make it last longer?** → ranked, quantified actions ("Store at 4 °C: +5.3 days")

Typical users: dairy and meat processors, cloud kitchens, quick-commerce dark stores, cold-chain
logistics and QA teams.

<a id="solution"></a>

## 🔬 How it works

### Architecture

```mermaid
flowchart LR
    subgraph IN["📥 Inputs"]
        A1["Product & packaging"]
        A2["Storage temperature<br/>& humidity"]
        A3["Lab values<br/>pH · aw · microbial load"]
        A4["Cold-chain break<br/>or logger CSV"]
    end
    subgraph ML["🧠 Model pipeline (scikit-learn)"]
        B1["Domain features<br/>temperature growth index,<br/>log headroom, abuse growth-days"]
        B2["Gradient boosting<br/>on log(shelf life)"]
        B1 --> B2
    end
    subgraph OUT["📤 Outputs"]
        C1["Shelf life (days)<br/>+ 90 % range"]
        C5["Safety Hold<br/>2 h / 4 h rule"]
        C2["Remaining days &<br/>Fresh / Consume Soon / Spoiled"]
        C3["What-if temperature curve"]
        C4["Ranked fixes<br/>e.g. 'Store at 4 °C: +4.5 days'"]
    end
    IN --> B1
    B2 --> C1 --> C2
    A4 --> C5 --> C2
    B2 --> C3
    B2 --> C4
    OUT --> UI["🖥️ Streamlit app · CLI · Python API"]
```

### Training workflow

```mermaid
flowchart LR
    P["products.py<br/>12 products + food-science parameters"] --> S["simulate.py<br/>Ratkowsky + gamma-concept kinetics<br/>12,000 batches + 10 % noise"]
    S --> D[("data/food_shelf_life.csv")]
    D --> SPLIT["Stratified 80/20 split by product"]
    SPLIT --> CV["5-fold CV: 5 candidate models"]
    CV --> BEST["Best: gradient boosting + domain features"]
    BEST --> EVAL["Hold-out evaluation<br/>MAE · MAPE · R² · status accuracy · per product"]
    EVAL --> ART["models/*.joblib · reports/metrics.json · reports/figures/"]
    ART --> APP["Streamlit app"]
    T["pytest: food-science sanity checks<br/>+ model quality gates"] -.-> S
    T -.-> BEST
```

### 1. Data: predictive-microbiology simulation

Public shelf-life datasets are small, single-product and rarely record storage conditions, so the
dataset (`data/food_shelf_life.csv`, 12,000 batches) is **generated from established kinetic models**,
which makes every number explainable:

| Driver | Food-science model used |
|---|---|
| Temperature | Ratkowsky square-root model: √μ = b (T − T<sub>min</sub>) |
| pH, water activity | Gamma concept (Zwietering et al.): each hurdle scales growth rate |
| Packaging | Relative growth rate: Air 1.0, Sealed 0.8, Vacuum 0.7, MAP 0.6 |
| Preservatives | ×0.7 growth rate (sorbate / propionate / nisin) |
| Initial microbial load | More log-headroom to the spoilage level → longer life |
| Cold-chain abuse | Hours at 25 °C consume shelf life at the faster 25 °C rate |
| Relative humidity | Wilting of leafy produce (dry), mould on bakery goods (humid) |

Each product's reference shelf life, minimum growth temperature, pH and a<sub>w</sub> range and
spoilage threshold are documented in [`src/shelflife/products.py`](src/shelflife/products.py).
Unit tests check the simulator behaves like real food (warmer → shorter, MAP → longer, etc.).

> **Using real data:** the CSV schema is the contract. Replace the simulated file with
> challenge-test or storage-trial data and run `make train`; the pipeline is unchanged.

### 2. Model selection (5-fold cross-validation)

![Model comparison](reports/figures/model_comparison.png)

| Model | CV MAE (days) | CV MAPE | R² |
|---|---|---|---|
| **Gradient boosting + domain features** | **1.00** | **12.7 %** | **0.966** |
| Gradient boosting | 1.04 | 12.8 % | 0.962 |
| Random forest | 1.52 | 20.7 % | 0.922 |
| Ridge regression (log target) | 2.38 | 30.8 % | 0.797 |
| Product median (the "label" baseline) | 5.72 | 107.5 % | 0.143 |

Shelf life is modelled on a **log scale** because its drivers are multiplicative.

### 3. Does the model understand food science?

The model's temperature response (solid) tracks the kinetic ground truth (dotted) for every product:

![Temperature curves](reports/figures/temperature_curves.png)

| Predicted vs actual | What drives shelf life? |
|---|---|
| ![Predicted vs actual](reports/figures/predicted_vs_actual.png) | ![Feature importance](reports/figures/feature_importance.png) |

| Error by product | Quality status |
|---|---|
| ![Error by product](reports/figures/error_by_product.png) | ![Confusion](reports/figures/status_confusion.png) |

Status errors happen almost only between neighbouring classes, near the 50 % / 100 % boundaries.

### 4. Spoilage is not safety

Pathogens can reach a dangerous level before food smells or looks bad, so a shelf-life model alone is not
enough. [`safety.py`](src/shelflife/safety.py) applies a separate rule to the seven temperature-controlled products (milk, paneer,
chicken, mutton, fish, cooked rice, spinach): the 2-hour / 4-hour rule used by FSANZ, counted
above the 8 °C legal chill limit in the UK. More than 4 warm hours puts the batch on **Safety Hold**, whatever the
model says. Before this rule, chicken left at 25 °C for 12 hours could still come back as "Fresh".

### 5. Temperature-logger files

[`logger.py`](src/shelflife/logger.py) reads a CSV with `hours` and `temp_c`, adds up the share of shelf life used at every
logged temperature, and reports what is left, the hours above 8 °C and the constant temperature that would
have done the same damage. A sample trace is in `data/sample_logger.csv`.

<a id="tech-stack"></a>

## 🛠️ Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| Data | pandas, NumPy |
| Domain modelling | Ratkowsky square-root model, gamma concept (predictive microbiology) |
| Machine learning | scikit-learn: HistGradientBoosting, Random Forest, Ridge, custom transformer, permutation importance |
| Visualisation | Matplotlib, Seaborn, Plotly |
| App | Streamlit (deployable to Streamlit Community Cloud) |
| Quality | pytest (50 tests), ruff, GitHub Actions CI |

## 🗂️ Dataset

- `data/food_shelf_life.csv`: 12,000 batches, 12 products (simulated, see above)
- `data/sample_batches.csv`: 10 ready-made demo batches for the app and CLI
- `data/sample_logger.csv`: example temperature-logger export
- `data/foodkeeper_reference.csv`: storage times from USDA FoodKeeper for 8 products

| Column | Meaning | Unit |
|---|---|---|
| `product`, `category` | Food product and its group | text |
| `storage_temp_c` | Storage temperature | °C |
| `relative_humidity_pct` | Storage relative humidity | % |
| `ph` | Product pH | – |
| `water_activity` | Water activity (a<sub>w</sub>) | 0–1 |
| `initial_microbial_load_log_cfu_g` | Microbial count at packing | log10 CFU/g |
| `packaging` | Air, Sealed, Vacuum or MAP | text |
| `preservative` | Permitted preservative added | 0 / 1 |
| `temp_abuse_hours` | Cold-chain break at ~25 °C | hours |
| `shelf_life_days` | **Target:** days until the spoilage level is reached | days |
| `days_in_storage` | Age of the batch when inspected | days |
| `quality_status` | Fresh (<50 % of life used), Consume Soon (50–100 %), Spoiled | text |

<a id="screenshots"></a>

## 🖥️ Streamlit app: screenshots

All screenshots are taken from the running app (`make app`).

**1. Fresh batch:** paneer at 4 °C, 1 day in storage. Shows shelf life, remaining days, status,
an interactive temperature what-if curve and ranked, quantified advice.

![Fresh paneer](docs/screenshots/01_fresh_paneer.png)

**2. Safety Hold:** raw chicken that spent about 6 hours warm. Only 22 % of its shelf life is used, but it must
not be sold. The USDA home-storage advice is shown under the fixes.

![Safety hold](docs/screenshots/02_safety_hold.png)

**3. Temperature logger:** upload a data-logger export and see how much life the real temperatures used.

![Temperature logger](docs/screenshots/03_temperature_logger.png)

**4. Batch upload:** score a whole CSV of batches and download the predictions.

![Batch upload](docs/screenshots/04_batch_upload.png)

**5. Model performance:** live test-set metrics and evaluation charts.

![Model performance](docs/screenshots/05_model_performance.png)

<a id="run-it"></a>

## 🚀 Quick start

```bash
git clone https://github.com/digvijay-data/food-shelf-life-predictor.git
cd food-shelf-life-predictor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install            # or: pip install -r requirements-dev.txt && pip install -e .

make train              # regenerate data, compare models, save model + figures (~30 s)
make test               # 50 tests
make checks             # compare with measured growth rates, USDA FoodKeeper and real fridge logs
make app                # streamlit run app/streamlit_app.py
```

Score a CSV from the command line:

```bash
python -m shelflife.cli data/sample_batches.csv -o predictions.csv
```

Use it from Python:

```python
from shelflife.predictor import ShelfLifePredictor

model = ShelfLifePredictor()
batch = dict(product="Raw Chicken", storage_temp_c=8, relative_humidity_pct=80, ph=6.2,
             water_activity=0.99, initial_microbial_load_log_cfu_g=4.3, packaging="Air",
             preservative=0, temp_abuse_hours=6)

model.predict(batch, days_in_storage=1.5)
# Prediction(shelf_life_days=1.98, remaining_days=0.0, status='Safety Hold', low_days=1.56, high_days=2.52, ...)
model.recommendations(batch)
# ['Switch packaging from Air to MAP: +2.1 days', 'Store at 4 °C instead of 8 °C: +1.8 days', ...]
```

## 🌐 Live demo

**[food-shelf-life-predictor.streamlit.app](https://food-shelf-life-predictor.streamlit.app)**

To deploy your own copy (free):

1. Fork or push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick this repo.
3. Branch `main`, main file `app/streamlit_app.py`, app URL `food-shelf-life-predictor`.
4. Under *Advanced settings* choose Python 3.12 and click **Deploy**.

The trained model ships with the repo. If the cloud's scikit-learn version cannot load it,
the app retrains itself on first start (about 30 seconds).

## 📁 Project structure

```
food-shelf-life-predictor/
├── app/streamlit_app.py          # interactive demo
├── data/
│   ├── food_shelf_life.csv       # 12,000 simulated batches
│   ├── sample_batches.csv        # 10 demo batches for the CLI / app
│   ├── sample_logger.csv         # example temperature-logger export
│   └── foodkeeper_reference.csv  # USDA storage times used as a check
├── docs/
│   ├── screenshots/              # demo GIF + app screenshots
│   └── diagrams/                 # architecture + training workflow (PNG)
├── models/shelf_life_model.joblib
├── notebooks/01_eda_and_modeling.ipynb   # EDA, hurdle analysis, model walkthrough
├── reports/
│   ├── metrics.json              # every metric, per product
│   ├── real_data_checks.json     # results against measured data
│   ├── model_comparison.csv
│   └── figures/                  # charts used in this README
├── scripts/check_against_real_data.py   # growth rates, FoodKeeper, fridge logs
├── src/shelflife/
│   ├── products.py               # product catalogue + food-science parameters
│   ├── simulate.py               # kinetic data generator + quality status
│   ├── features.py               # domain feature engineering (sklearn transformer)
│   ├── modeling.py               # candidate models + metrics
│   ├── train.py                  # end-to-end training pipeline
│   ├── safety.py                 # 2 h / 4 h rule → Safety Hold
│   ├── logger.py                 # shelf life used along a temperature trace
│   ├── predictor.py              # inference, what-if curves, recommendations
│   ├── plots.py                  # report figures
│   └── cli.py                    # batch scoring CLI
├── tests/                        # simulator, model-quality and API tests
├── .github/workflows/ci.yml      # lint + retrain + tests on every push
└── Makefile
```

## ⚠️ Limitations

- Trained on **simulated** data grounded in predictive microbiology: the numbers are indicative, not a
  replacement for a challenge test or a regulatory (FSSAI) shelf-life study.
- One dominant spoilage mode per product; real products can also fail by oxidation, staling or texture loss.
- The 90 % range covers batch-to-batch variation in the simulation, not the gap between simulation and reality.
- Raw meat and fish predictions are longer than USDA home-storage advice. Follow the shorter figure.
- The Safety Hold is a time-and-temperature screen. It cannot see contamination, and it does not replace a HACCP plan.

## 🛣️ Roadmap

- Retrain on a client's own challenge-test or storage-trial data
- Live feed from IoT temperature sensors
- FastAPI endpoint + Docker image for integration into ERP / WMS systems

## 👤 About

Built by **Digvijay** ([@digvijay-data](https://github.com/digvijay-data)), with a Food Technology background,
working in data science and ML. Available for freelance work on food-industry analytics, quality and
shelf-life modelling, and end-to-end ML apps.

## 📄 License

MIT. See [LICENSE](LICENSE).
