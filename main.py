from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent

app = FastAPI(title="House Price Predictor")

# Load the trained model once, when the app starts
model = joblib.load(BASE_DIR / "model.pkl")

# Must be the same order as the columns used in train.py
FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]


class HouseInput(BaseModel):
    longitude: float = Field(..., ge=-125, le=-114)
    latitude: float = Field(..., ge=32, le=42.5)
    housing_median_age: float = Field(..., ge=1, le=100)
    total_rooms: float = Field(..., gt=0)
    total_bedrooms: float = Field(..., gt=0)
    population: float = Field(..., gt=0)
    households: float = Field(..., gt=0)
    median_income: float = Field(..., gt=0, le=20)


@app.post("/predict")
def predict(data: HouseInput):
    row = pd.DataFrame([[getattr(data, f) for f in FEATURES]], columns=FEATURES)
    price = float(model.predict(row)[0])
    return {"predicted_price": round(price, 2)}


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")
