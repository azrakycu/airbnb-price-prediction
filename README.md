# Airbnb Price Prediction

Predicting Airbnb listing prices across 10 international cities with machine learning regression models, comparing **Linear Regression**, **Random Forest** and **Gradient Boosting**, with feature importance, cross-validation and an ablation study.

Developed as a term project for **SENG 410-Data Mining** (Department of Software Engineering, Ankara Yıldırım Beyazıt University).

📄 **Full research report:** [docs/SENG410_Airbnb_Price_Prediction.pdf](docs/SENG410_Airbnb_Price_Prediction.pdf)

---

## Key Results

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 187.32 | 104,368 | 323.06 | 0.569 |
| **Random Forest** | **143.81** | **77,005** | **277.50** | **0.682** |
| Gradient Boosting | 163.24 | 93,812 | 306.29 | 0.612 |

- **Random Forest** performed best on every metric (hold-out R² = 0.682).
- **5-fold cross-validation** of Random Forest: mean R² = **0.634 ± 0.038**.
- **Location is the dominant price driver:** removing the city features drops R² from 0.682 to 0.251, while removing review scores only drops it to 0.674.

<p align="center">
  <img src="figures/model_comparison.png" width="48%" alt="Model comparison (R²)">
  <img src="figures/actual_vs_predicted.png" width="48%" alt="Random Forest: actual vs predicted">
</p>

---

## Dataset

- **Source:** [Airbnb Listings & Reviews (Kaggle)](https://www.kaggle.com/datasets/mysarahmadbhat/airbnb-listings-reviews), file `Listings.csv`
- **Size:** 279,712 listings in raw form, **270,129** after preprocessing
- **Cities (10):** Paris, New York, Sydney, Rome, Rio de Janeiro, Istanbul, Mexico City, Bangkok, Cape Town, Hong Kong
- **Target:** `price` (nightly listing price, in each country's local currency)

| Category | Variables |
|---|---|
| Target | `price` |
| Accommodation | `room_type`, `property_type`, `accommodates`, `bedrooms` |
| Booking | `minimum_nights`, `maximum_nights`, `instant_bookable` |
| Host | `host_is_superhost`, `host_total_listings_count` |
| Reviews | `review_scores_rating`, `review_scores_accuracy`, `review_scores_cleanliness`, `review_scores_location`, `review_scores_value` |
| Location | `city` |

The dataset is not included in this repository (~415 MB). See [data/README.md](data/README.md) for download instructions.

---

## Tech Stack

Python 3.11 · pandas · NumPy · scikit-learn · Matplotlib · seaborn

---

## Preprocessing Pipeline

1. **Feature selection:** keep the 16 columns listed above.
2. **Category reduction:** keep the 10 most frequent `property_type` values and group the rest as `"Other"`.
3. **Missing values:** median imputation for numerical features; missing `host_is_superhost` is filled with `"f"`.
4. **Outlier removal:** keep listings with `20 < price < 3000`.
5. **Binary encoding:** `host_is_superhost` and `instant_bookable` map `t`/`f` to `1`/`0`.
6. **One-hot encoding:** `city`, `room_type` and `property_type` (`drop_first=True`).
7. **Train/test split:** 80% / 20%, `random_state=42`.
8. **Feature scaling:** `StandardScaler`, fitted on the training set only.

Result: **270,129 rows × 35 columns** (34 predictors + `price`).

<p align="center">
  <img src="figures/price_distribution.png" width="48%" alt="Price distribution">
  <img src="figures/correlation_matrix.png" width="48%" alt="Correlation matrix">
</p>

Prices are strongly right-skewed even after outlier removal, and review scores correlate only weakly with price. Both observations motivated the use of non-linear models.

---

## Models

| Model | Configuration |
|---|---|
| Linear Regression | scikit-learn defaults (baseline), standardized features |
| Random Forest | `n_estimators=150`, `max_depth=20`, `random_state=42`, `n_jobs=-1`, raw features |
| Gradient Boosting | `n_estimators=200`, `learning_rate=0.05`, `max_depth=5`, `random_state=42`, standardized features |

**Evaluation metrics:** MAE, MSE, RMSE and R² on the 20% hold-out set, plus 5-fold cross-validation (R²) for the best model.

---

## Results

### Cross-Validation (Random Forest, 5-fold)

| Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | Std |
|---:|---:|---:|---:|---:|---:|---:|
| 0.663 | 0.639 | 0.559 | 0.653 | 0.657 | **0.634** | 0.038 |

### Feature Importance (Random Forest, top 10)

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `city_Cape Town` | 0.161 |
| 2 | `bedrooms` | 0.110 |
| 3 | `city_Mexico City` | 0.089 |
| 4 | `city_Rio de Janeiro` | 0.065 |
| 5 | `city_Sydney` | 0.061 |
| 6 | `host_total_listings_count` | 0.056 |
| 7 | `accommodates` | 0.053 |
| 8 | `city_Rome` | 0.052 |
| 9 | `city_Paris` | 0.045 |
| 10 | `city_New York` | 0.038 |

<p align="center">
  <img src="figures/feature_importance.png" width="80%" alt="Top 10 feature importances">
</p>

### Ablation Study

| Configuration | R² |
|---|---:|
| Full model | 0.682 |
| Without location features | 0.251 |
| Without review features | 0.674 |

<p align="center">
  <img src="figures/ablation_study.png" width="60%" alt="Ablation study">
</p>

**Takeaway:** geographical location and accommodation size (bedrooms, capacity) explain most of the price variation. Review scores add very little predictive value.

---

## Project Structure

```
airbnb-price-prediction/
├── src/
│   └── airbnb_price_prediction.py   # full pipeline: preprocessing, models, CV, importance, ablation, plots
├── data/
│   └── README.md                    # dataset download instructions (data not tracked)
├── docs/
│   ├── SENG410_Airbnb_Price_Prediction.pdf   # IEEE-format research report
│   └── latex/main.tex                        # LaTeX source of the report
├── figures/                         # plots used in the report and this README
├── outputs/                         # created on run: results.json + regenerated figures (not tracked)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation & Usage

```bash
git clone https://github.com/azrakycu/airbnb-price-prediction.git
cd airbnb-price-prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `Listings.csv` into `data/raw/` (see [data/README.md](data/README.md)). The script reads `Listings.csv` from the current working directory, so run it from that folder:

```bash
cd data/raw
python ../../src/airbnb_price_prediction.py
```

The full run takes about 5 minutes on a 16-core laptop. It prints all metrics and writes:

- `outputs/results.json`: model metrics, cross-validation scores, top-10 feature importances and ablation results
- `outputs/figures/`: the six figures shown above

> **Reproducibility note:** The original modeling code was lost after the report was written. It was rewritten from the configuration documented in the report, and running it reproduces every reported number exactly: all metrics for the three models, the five cross-validation folds, the top-10 feature importances and the ablation results.

---

## Limitations & Future Work

- Prices are in each country's local currency and were not converted, so absolute error metrics (MAE, RMSE) mix currencies.
- R² = 0.682 leaves room for improvement. The report suggests temporal features, neighborhood-level/geospatial features, XGBoost-style ensembles and NLP on review text as next steps.

---

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset is subject to its original Kaggle license and is not redistributed here.

## Author

**Azra Kuyucu**, Software Engineering, Ankara Yıldırım Beyazıt University
