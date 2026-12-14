import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import (
train_test_split,
cross_val_score
)

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import (
LinearRegression
)

from sklearn.ensemble import (
RandomForestRegressor,
GradientBoostingRegressor
)

from sklearn.metrics import (
mean_absolute_error,
mean_squared_error,
r2_score
)


df = pd.read_csv(
"Listings.csv",
encoding="latin1",
low_memory=False
)

top_property = (
df["property_type"]
.value_counts()
.head(10)
.index
)

df["property_type"] = (
df["property_type"]
.where(
df["property_type"]
.isin(top_property),
"Other"
)
)

cols = [
'price',
'city',
'room_type',
'property_type',
'accommodates',
'bedrooms',
'minimum_nights',
'maximum_nights',
'host_is_superhost',
'host_total_listings_count',
'review_scores_rating',
'review_scores_accuracy',
'review_scores_cleanliness',
'review_scores_location',
'review_scores_value',
'instant_bookable'
]

df_model = df[cols].copy()

num_cols = [
'bedrooms',
'host_total_listings_count',
'review_scores_rating',
'review_scores_accuracy',
'review_scores_cleanliness',
'review_scores_location',
'review_scores_value'
]

for col in num_cols:

 df_model[col] = (
 df_model[col]
 .fillna(
 df_model[col]
 .median()
 )
 )

df_model["host_is_superhost"] = (
df_model["host_is_superhost"]
.fillna("f")
)

df_model = df_model[
(df_model["price"]>20)
&
(df_model["price"]<3000)
]

binary_map = {
"t":1,
"f":0
}

df_model["host_is_superhost"] = (
df_model["host_is_superhost"]
.map(binary_map)
)

df_model["instant_bookable"] = (
df_model["instant_bookable"]
.map(binary_map)
)

df_model = pd.get_dummies(
df_model,
columns=[
"city",
"room_type",
"property_type"
],
drop_first=True
)

X = df_model.drop(
columns=["price"]
)

y = df_model["price"]

X_train,X_test,y_train,y_test = (
train_test_split(
X,
y,
test_size=0.2,
random_state=42
)
)

scaler = StandardScaler()

X_train_scaled = (
scaler.fit_transform(
X_train
)
)

X_test_scaled = (
scaler.transform(
X_test
)
)


# ---------------------------------------------------------------------------
# Modeling, evaluation and analysis
# (reconstructed from the configuration described in the research report)
# ---------------------------------------------------------------------------

import json
import os

import seaborn as sns

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "outputs"
)
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

results = {}


def evaluate(model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    mse = mean_squared_error(y_te, pred)
    return pred, {
        "MAE": round(mean_absolute_error(y_te, pred), 2),
        "MSE": round(mse, 0),
        "RMSE": round(np.sqrt(mse), 2),
        "R2": round(r2_score(y_te, pred), 3),
    }


# --- Exploratory plots ------------------------------------------------------

plt.figure(figsize=(8, 5))
plt.hist(df_model["price"], bins=50)
plt.title("Distribution of Airbnb Listing Prices")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.savefig(os.path.join(FIG_DIR, "price_distribution.png"), dpi=200)
plt.close()

corr_cols = [
    "price",
    "accommodates",
    "bedrooms",
    "minimum_nights",
    "maximum_nights",
    "review_scores_rating",
    "review_scores_value",
]
plt.figure(figsize=(10, 6))
sns.heatmap(df_model[corr_cols].corr(), annot=True)
plt.title("Correlation Matrix")
plt.savefig(os.path.join(FIG_DIR, "correlation_matrix.png"), dpi=200)
plt.close()


# --- Model comparison -------------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=150, max_depth=20, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42
    ),
}

# Linear Regression and Gradient Boosting use the standardized features;
# Random Forest uses the raw features (tree splits do not need scaling).
model_inputs = {
    "Linear Regression": (X_train_scaled, X_test_scaled),
    "Random Forest": (X_train, X_test),
    "Gradient Boosting": (X_train_scaled, X_test_scaled),
}

predictions = {}
results["models"] = {}
for name, model in models.items():
    X_tr, X_te = model_inputs[name]
    pred, metrics = evaluate(model, X_tr, X_te, y_train, y_test)
    predictions[name] = pred
    results["models"][name] = metrics
    print(f"{name}: {metrics}")

plt.figure(figsize=(7, 5))
plt.bar(
    ["Linear", "Random Forest", "Gradient Boosting"],
    [m["R2"] for m in results["models"].values()],
)
plt.title("Model Comparison")
plt.ylabel("R²")
plt.savefig(os.path.join(FIG_DIR, "model_comparison.png"), dpi=200)
plt.close()

rf = models["Random Forest"]

plt.figure(figsize=(8, 8))
plt.scatter(y_test, predictions["Random Forest"], alpha=0.3)
plt.plot([0, 3000], [0, 3000])
plt.title("Random Forest: Actual vs Predicted")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.savefig(os.path.join(FIG_DIR, "actual_vs_predicted.png"), dpi=200)
plt.close()


# --- Cross-validation (best model) -----------------------------------------

cv_scores = cross_val_score(
    RandomForestRegressor(
        n_estimators=150, max_depth=20, random_state=42, n_jobs=-1
    ),
    X,
    y,
    cv=5,
    scoring="r2",
)
results["cross_validation"] = {
    "scores": [round(s, 3) for s in cv_scores],
    "mean": round(cv_scores.mean(), 3),
    "std": round(cv_scores.std(), 3),
}
print("Cross-validation:", results["cross_validation"])


# --- Feature importance -----------------------------------------------------

importances = (
    pd.Series(rf.feature_importances_, index=X.columns)
    .sort_values(ascending=False)
    .head(10)
)
results["feature_importance_top10"] = {
    k: round(v, 3) for k, v in importances.items()
}
print("Top 10 features:\n", importances.round(3))

plt.figure(figsize=(12, 5))
plt.barh(importances.index[::-1], importances.values[::-1])
plt.title("Top 10 Most Important Features")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=200)
plt.close()


# --- Ablation study ---------------------------------------------------------

location_cols = [c for c in X.columns if c.startswith("city_")]
review_cols = [c for c in X.columns if c.startswith("review_scores_")]

ablation = {"Full Model": results["models"]["Random Forest"]["R2"]}
for label, drop_cols in [
    ("Without Location", location_cols),
    ("Without Reviews", review_cols),
]:
    _, metrics = evaluate(
        RandomForestRegressor(
            n_estimators=150, max_depth=20, random_state=42, n_jobs=-1
        ),
        X_train.drop(columns=drop_cols),
        X_test.drop(columns=drop_cols),
        y_train,
        y_test,
    )
    ablation[label] = metrics["R2"]
results["ablation_r2"] = ablation
print("Ablation:", ablation)

plt.figure(figsize=(8, 5))
plt.bar(["Full", "No Location", "No Reviews"], list(ablation.values()))
plt.title("Effect of Feature Removal")
plt.ylabel("R²")
plt.savefig(os.path.join(FIG_DIR, "ablation_study.png"), dpi=200)
plt.close()


with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
    json.dump(results, f, indent=2)

print(f"Results and figures saved to {os.path.abspath(OUTPUT_DIR)}")
