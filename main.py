import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent

app = FastAPI(title="Bengaluru House Price Predictor")

# Load the trained model and the list of locations once, when the app starts
model = joblib.load(BASE_DIR / "model.pkl")
with open(BASE_DIR / "locations.json") as f:
    LOCATIONS = json.load(f)

# Must be the same columns as used in train.py
FEATURES = ["location", "total_sqft", "bath", "bhk"]


class HouseInput(BaseModel):
    location: str = Field(..., min_length=1)
    total_sqft: float = Field(..., ge=300, le=6000)
    bhk: int = Field(..., ge=1, le=10)
    bath: int = Field(..., ge=1, le=10)


@app.get("/locations")
def locations():
    return {"locations": LOCATIONS}


@app.post("/predict")
def predict(data: HouseInput):
    # a location the model has not seen is treated as "other"
    location = data.location if data.location in LOCATIONS else "other"
    row = pd.DataFrame(
        [[location, data.total_sqft, data.bath, data.bhk]], columns=FEATURES
    )
    lakhs = max(float(model.predict(row)[0]), 0)
    return {
        "predicted_price_lakhs": round(lakhs, 2),
        "predicted_price_rupees": round(lakhs * 100000),
        "location_used": location,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")
