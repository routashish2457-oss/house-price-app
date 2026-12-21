# House Price Predictor (Docker + FastAPI + ML)

Dataset: Kaggle "California Housing Prices" (housing.csv)
Model: Random Forest (R2 about 0.82 on the test set)

## Run locally
    pip install -r requirements.txt
    python train.py            # optional, model.pkl is already included
    uvicorn main:app --reload
Then open `http://127.0.0.1:8000` in your browser (API docs at `/docs`).

## Run with Docker
    docker build -t house-price-app .
    docker run -p 8000:8000 house-price-app
Then open `http://127.0.0.1:8000` in your browser (API docs at `/docs`).
## Files
- train.py: cleans data, trains Linear Regression and Random Forest, saves the better one to model.pkl
- main.py: FastAPI backend, POST /predict and serves the UI
- static/index.html: UI page that calls /predict
- Dockerfile, requirements.txt: container setup
