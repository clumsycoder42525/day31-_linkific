from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

# Load model
with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI(title="Student Score Prediction API")

# Input schema
class StudentInput(BaseModel):
    hours_studied: float

# Health check endpoint
@app.get("/")
def health_check():
    return {"status": "API is running 🚀"}

# Prediction endpoint
@app.post("/predict")
def predict_score(data: StudentInput):
    hours = np.array([[data.hours_studied]])
    prediction = model.predict(hours)
    return {
        "hours_studied": data.hours_studied,
        "predicted_score": round(float(prediction[0]), 2)
    }
