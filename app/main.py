from fastapi import FastAPI
from pydantic import BaseModel
from app.model import predict_risk

app = FastAPI(title="Credit Risk Model API")


class CustomerData(BaseModel):
    recency: float
    frequency: float
    monetary: float


@app.get("/")
def home():
    return {"message": "Credit Risk API is running"}


@app.post("/predict")
def predict(data: CustomerData):

    result = predict_risk([
        data.recency,
        data.frequency,
        data.monetary
    ])

    return result