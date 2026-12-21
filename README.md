# Bengaluru House Price Predictor (Docker + FastAPI + ML)

Dataset: Bengaluru House Data (Kaggle / GitHub copy), 13,320 listings, price in lakhs of rupees
Model: Gradient Boosting (R2 about 0.75 on the test set), compared with Linear Regression and Random Forest
Inputs: locality, area (sq ft), bedrooms (BHK), bathrooms

## Run locally (VS Code)
    python -m venv venv
    venv\Scripts\activate
    python -m pip install -r requirements.txt
    python train.py            # optional, model.pkl is already included
    python -m uvicorn main:app --reload
Then open `http://127.0.0.1:8000` in your browser (API docs at `/docs`).

## Run with Docker
    docker build -t house-price-india .
    docker run -p 8000:8000 house-price-india
Then open `http://localhost:8000` in your browser.

## Files
- train.py: cleans data, trains 3 models, saves the best one to model.pkl and the locality list to locations.json
- main.py: FastAPI backend, GET /locations, POST /predict, and serves the UI
- static/index.html: UI page that calls the API
- Dockerfile, requirements.txt: container setup
