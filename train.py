import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load the data
housing = pd.read_csv("housing.csv")

# 2. Clean the data
housing = housing.dropna()
housing = housing.drop(columns=["ocean_proximity"])
X = housing.drop(columns=["median_house_value"])
y = housing["median_house_value"]
print("Data shape:", X.shape, y.shape)

# 3. Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train two models and compare
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_score = r2_score(y_test, lr.predict(X_test))
print("Linear Regression R2:", round(lr_score, 4))

rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_score = r2_score(y_test, rf_pred)
print("Random Forest R2:", round(rf_score, 4))
print("Random Forest MAE ($):", round(mean_absolute_error(y_test, rf_pred)))

# 5. Save the better model
best = rf if rf_score > lr_score else lr
joblib.dump(best, "model.pkl", compress=3)
print("Saved:", type(best).__name__, "-> model.pkl")
print("Feature order:", list(X.columns))
