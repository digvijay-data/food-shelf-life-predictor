# 🥛 Food Quality & Shelf-Life Predictor

**Predict how many days a food batch stays safe and acceptable, from its storage conditions, and get quantified advice to make it last longer.**

[![CI](https://github.com/digvijay-data/food-shelf-life-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/digvijay-data/food-shelf-life-predictor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-gradient%20boosting-orange)
![Streamlit](https://img.shields.io/badge/demo-Streamlit-ff4b4b)
![License](https://img.shields.io/badge/license-MIT-green)

Built by a **Food Technologist turned data scientist**: the model combines gradient boosting with
predictive-microbiology domain knowledge (Ratkowsky temperature model, gamma-concept hurdles) across
**12 Indian and global food products**, from paneer and dahi to raw chicken, idli batter and orange juice.

![App screenshot](docs/screenshots/01_fresh_paneer.png)

---

## ✨ Results at a glance

| Metric (2,400 held-out batches) | Value |
|---|---|
| **R²** | **0.963** |
| **Mean absolute error** | **1.00 day** |
| Mean absolute % error | 11.9 % |
| Predictions within ±20 % of actual | 85.7 % |
| Fresh / Consume Soon / Spoiled accuracy | 87.3 % (macro-F1 0.87) |
| Error reduction vs "label shelf life" baseline | **82.6 %** |

> The data include ~10 % batch-to-batch noise by design, so ~8 % MAPE is the best any model can do.
> The model is within a few points of that floor.

## 🧩 The business problem

Food businesses print a single "best before" date assuming ideal storage. Reality is messier:
a 6-hour cold-chain break, a warm retail chiller or a switch from MAP to an air pack can halve
the real shelf life. The result is **food waste** (good stock thrown away) and **food-safety risk**
(spoiled stock sold).

This tool answers three questions for any batch:

1. **How long will it last** under *these* conditions? → predicted shelf life (days)
2. **Can I still sell it?** → Fresh / Consume Soon / Spoiled, given days already in storage
3. **How do I make it last longer?** → ranked, quantified actions ("Store at 4 °C: +5.3 days")

Typical users: dairy and meat processors, cloud kitchens, quick-commerce dark stores, cold-chain
logistics and QA teams.

## 🔬 How it works

```
 Batch data ─► Domain features ─► Gradient boosting (log target) ─► Shelf life (days)
 (product, T, RH, pH,  (temperature growth index,                     │
  aw, microbial load,   log headroom to spoilage,                     ├─► Remaining days + status
  packaging, abuse h)   abuse growth-days, ...)                       └─► What-if curves + advice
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

## 🖥️ Streamlit app: screenshots

All screenshots are taken from the running app (`make app`).

**1. Fresh batch:** paneer at 4 °C, 1 day in storage. Shows shelf life, remaining days, status,
an interactive temperature what-if curve and ranked, quantified advice.

![Fresh paneer](docs/screenshots/01_fresh_paneer.png)

**2. Spoiled batch:** raw chicken stored at 12 °C after an 8-hour cold-chain break. The app flags it
as *Spoiled* and shows that storing at 4 °C would have added 2.7 days.

![Spoiled chicken](docs/screenshots/02_spoiled_chicken.png)

**3. Lab / process parameters:** QA teams can enter measured pH, water activity, initial microbial
load and humidity. Here, pasteurized milk on day 7 is *Consume Soon*.

![Milk with lab parameters](docs/screenshots/03_milk_lab_parameters.png)

**4. Batch upload:** score a whole CSV of batches and download the predictions.

![Batch upload](docs/screenshots/04_batch_upload.png)

**5. Model performance:** live test-set metrics and evaluation charts.

![Model performance](docs/screenshots/05_model_performance.png)

## 🚀 Quick start

```bash
git clone https://github.com/digvijay-data/food-shelf-life-predictor.git
cd food-shelf-life-predictor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install            # or: pip install -r requirements-dev.txt && pip install -e .

make train              # regenerate data, compare models, save model + figures (~30 s)
make test               # 34 tests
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
# Prediction(shelf_life_days=1.98, remaining_days=0.48, status='Consume Soon', ...)
model.recommendations(batch)
# ['Switch packaging from Air to MAP: +2.1 days', 'Store at 4 °C instead of 8 °C: +1.8 days', ...]
```

## 📁 Project structure

```
food-shelf-life-predictor/
├── app/streamlit_app.py          # interactive demo
├── data/
│   ├── food_shelf_life.csv       # 12,000 simulated batches
│   └── sample_batches.csv        # 10 demo batches for the CLI / app
├── docs/screenshots/              # app screenshots used in this README
├── models/shelf_life_model.joblib
├── notebooks/01_eda_and_modeling.ipynb   # EDA, hurdle analysis, model walkthrough
├── reports/
│   ├── metrics.json              # every metric, per product
│   ├── model_comparison.csv
│   └── figures/                  # charts used in this README
├── src/shelflife/
│   ├── products.py               # product catalogue + food-science parameters
│   ├── simulate.py               # kinetic data generator + quality status
│   ├── features.py               # domain feature engineering (sklearn transformer)
│   ├── modeling.py               # candidate models + metrics
│   ├── train.py                  # end-to-end training pipeline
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
- Storage temperature is treated as constant after any abuse event.

## 🛣️ Roadmap

- Prediction intervals with quantile gradient boosting
- Dynamic temperature profiles from IoT data-logger time series
- FastAPI endpoint + Docker image for integration into ERP / WMS systems

## 👤 About

Built by **Digvijay** ([@digvijay-data](https://github.com/digvijay-data)), with a Food Technology background,
working in data science and ML. Available for freelance work on food-industry analytics, quality and
shelf-life modelling, and end-to-end ML apps.

## 📄 License

MIT. See [LICENSE](LICENSE).
