# Applied AI Engineering

I started this repo because most of my ML projects ended at `model.predict()` in a notebook. I wanted to learn what happens when another application needs to use that model.

## [01 · House Price Prediction API](./01-ml-predictor-api/)

I kept the model simple so I could focus on the backend. I trained a linear regression model, saved it with Joblib and built a FastAPI endpoint that takes house details as JSON and returns a price in INR.

One thing that clicked for me was the difference between loading the model and calling it. The app loads the saved model once when it starts. Each request reuses it.

[Run the API locally](./01-ml-predictor-api/#run-locally) · [Training code](./01-ml-predictor-api/train.py) · [API code](./01-ml-predictor-api/main.py)
