from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("model.pkl")

@app.get("/")
def home():
    return{"message": "ML API Running"}


@app.get("/predict")
def predict(hours: float, sleep: float):
    result = model.predict([[hours, sleep]])
    return {"prediction":int(result[0])}