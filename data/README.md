# Data

The dataset is **not included** in this repository because of its size (~415 MB) and because it is distributed under Kaggle's own terms.

**Source:** [Airbnb Listings & Reviews — Kaggle](https://www.kaggle.com/datasets/mysarahmadbhat/airbnb-listings-reviews)

## Setup

1. Download the dataset from Kaggle.
2. Place the extracted files in `data/raw/`:

```
data/raw/
├── Listings.csv                    # used by the pipeline (~158 MB)
├── Listings_data_dictionary.csv
├── Reviews.csv                     # not used by the pipeline
└── Reviews_data_dictionary.csv
```

Only `Listings.csv` is used. Note that the `price` column is expressed in each country's local currency (per the dataset's data dictionary).
