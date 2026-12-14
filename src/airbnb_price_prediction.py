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
