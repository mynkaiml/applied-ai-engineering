# House Price Prediction API

My first FastAPI project. I started with a function that took three numbers and returned a price. Then I connected it to `POST /predict` so I could send those numbers from a browser and get a JSON response.

## Run locally

From the root of the cloned repo, run these commands in a Python environment. I used Python 3.12.

```bash
cd 01-ml-predictor-api
python -m pip install -r requirements.txt
python train.py
python -m uvicorn main:app --reload
```

The training script creates `model.pkl` in the current folder. Run it before starting the API. I left the generated file out of Git so you can recreate it locally.

## Try a prediction

Open [the interactive docs](http://127.0.0.1:8000/docs), expand **POST /predict** and click **Try it out**. You can also send the same request from a second terminal.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"area": 1500, "bedrooms": 3, "age": 5}'
```

Example response

```json
{
  "predicted_price": 5908476.93,
  "currency": "INR"
}
```

I used the same input ranges as the data generator.

| Field | Unit | Accepted range |
| --- | --- | --- |
| `area` | Square feet | 500–4,999 |
| `bedrooms` | Rooms | 1–5 |
| `age` | Years | 0–29 |

Try changing `age` to `-1`. FastAPI returns a 422 response before the model runs. That helped me understand why I keep input validation in `HouseInput` and the prediction logic in `predict_price()`.

## A note on the data

I generated 1,000 examples with NumPy using a linear formula plus random noise. The model scored about 0.997 R² on the 20% test split. That makes sense because I gave linear regression a linear relationship to learn. The prices are fictional and don't reflect any real housing market.
