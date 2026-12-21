import json
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load the data (price is in lakhs of rupees)
housing = pd.read_csv("Bengaluru_House_Data.csv")
print("Raw data:", housing.shape)

# 2. Clean the data
housing = housing[["location", "size", "total_sqft", "bath", "price"]].dropna()

# "2 BHK" / "4 Bedroom" -> 2 / 4
housing["bhk"] = housing["size"].str.split().str[0].astype(int)


def to_sqft(value):
    # some rows are ranges like "2100 - 2850": use the average
    parts = str(value).split("-")
    try:
        if len(parts) == 2:
            return (float(parts[0]) + float(parts[1])) / 2
        return float(value)
    except ValueError:
        return None  # values like "34.46Sq. Meter" are dropped


housing["total_sqft"] = housing["total_sqft"].apply(to_sqft)
housing = housing.dropna()

# remove unrealistic rows (very small area per bedroom, bath count far above bedrooms)
housing = housing[housing["total_sqft"] / housing["bhk"] >= 300]
housing = housing[housing["bath"] < housing["bhk"] + 2]

# clean location names, then remove price-per-sqft outliers inside each location
housing["location"] = housing["location"].str.strip()
housing["price_per_sqft"] = housing["price"] * 100000 / housing["total_sqft"]
grp = housing.groupby("location")["price_per_sqft"]
mean = grp.transform("mean")
std = grp.transform("std").fillna(0)
keep = (std == 0) | ((housing["price_per_sqft"] > mean - std) & (housing["price_per_sqft"] <= mean + std))
housing = housing[keep]

# remove extreme listings (above Rs 5 crore or above 6000 sqft)
housing = housing[(housing["price"] <= 500) & (housing["total_sqft"] <= 6000)]

# group rare locations together
counts = housing["location"].value_counts()
rare = counts[counts <= 10].index
housing.loc[housing["location"].isin(rare), "location"] = "other"
print("Clean data:", housing.shape, "| locations:", housing["location"].nunique())

# 3. Features and target
X = housing[["location", "total_sqft", "bath", "bhk"]]
y = housing["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Pipeline: one-hot encode the location, pass the numbers through
prep = ColumnTransformer(
    [("loc", OneHotEncoder(handle_unknown="ignore"), ["location"])],
    remainder="passthrough",
)


def make(model):
    return Pipeline([("prep", prep), ("model", model)])


models = {}

lr = make(LinearRegression())
lr.fit(X_train, y_train)
models["Linear Regression"] = lr

rf = make(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
rf.fit(X_train, y_train)
models["Random Forest"] = rf

# Gradient boosting reads the location as a category (ordinal codes)
prep_gb = ColumnTransformer(
    [("loc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["location"])],
    remainder="passthrough",
)
gb = Pipeline([
    ("prep", prep_gb),
    ("model", HistGradientBoostingRegressor(categorical_features=[0], random_state=42)),
])
gb.fit(X_train, y_train)
models["Gradient Boosting"] = gb

scores = {}
for name, m in models.items():
    pred = m.predict(X_test)
    scores[name] = r2_score(y_test, pred)
    print(name, "-> R2:", round(scores[name], 4), "| MAE (lakhs):", round(mean_absolute_error(y_test, pred), 2))

# 5. Save the better model and the location list for the UI
best_name = max(scores, key=scores.get)
best = models[best_name]
joblib.dump(best, "model.pkl", compress=3)
locations = sorted(l for l in housing["location"].unique() if l != "other")
with open("locations.json", "w") as f:
    json.dump(locations, f)
print("Saved:", best_name, "-> model.pkl,", len(locations), "locations -> locations.json")
