import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="House Price Prediction API")
model = joblib.load("model.pkl")


class HouseInput(BaseModel):
    area: float = Field(ge=500, le=4999)
    bedrooms: int = Field(ge=1, le=5)
    age: int = Field(ge=0, le=29)


class HouseOutput(BaseModel):
    predicted_price: float
    currency: str = "INR"


def predict_price(area: float, bedrooms: int, age: int) -> float:
    data = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms],
        "age": [age]
    })
    prediction = model.predict(data)
    return float(prediction[0])


@app.get("/")
def home():
    return {"message": "House Price Prediction API is running"}


@app.post("/predict", response_model=HouseOutput)
def predict(data: HouseInput):
    price = predict_price(data.area, data.bedrooms, data.age)
    return {"predicted_price": round(price, 2)}
