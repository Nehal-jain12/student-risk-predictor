from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ARTIFACT = joblib.load(Path(__file__).resolve().parent.parent / "models" / "model.joblib")
MODEL = ARTIFACT["model"]
THRESHOLD = ARTIFACT["threshold"]
FEATURES = ARTIFACT["features"]
DEFAULTS = ARTIFACT["defaults"]

app = FastAPI(title="Student Dropout Risk API")


class StudentInput(BaseModel):
    data: dict[str, float]   # only the features you know; the rest use defaults


@app.get("/")
def home():
    return {"status": "ok", "features": FEATURES}


@app.post("/predict")
def predict(student: StudentInput):
    unknown = [k for k in student.data if k not in FEATURES]
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown features: {unknown}")

    row = DEFAULTS.copy()
    for name, value in student.data.items():
        row[name] = value

    X_row = pd.DataFrame([row])[FEATURES]
    probability = float(MODEL.predict_proba(X_row)[0, 1])

    return {
        "dropout_probability": round(probability, 3),
        "at_risk": probability >= THRESHOLD,
        "threshold": THRESHOLD,
    }