import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

np.random.seed(42)

area = np.random.randint(500, 5000, 1000)
bedrooms = np.random.randint(1, 6, 1000)
age = np.random.randint(0, 30, 1000)
noise = np.random.normal(0, 200000, 1000)

# Synthetic prices in INR, with age in years and area in square feet.
price = area * 3000 + bedrooms * 500000 - age * 20000 + noise

df = pd.DataFrame({
    "area": area,
    "bedrooms": bedrooms,
    "age": age,
    "price": price
})

X = df[["area", "bedrooms", "age"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

print("R2 score:", model.score(X_test, y_test))
print("Weights:", model.coef_)
print("Bias:", model.intercept_)

joblib.dump(model, "model.pkl")
print("Saved model.pkl")
