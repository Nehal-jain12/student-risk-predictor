import os
from pathlib import Path

import joblib
import pandas as pd
import shap
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from groq import Groq
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

ARTIFACT = joblib.load(BASE_DIR / "models" / "model.joblib")
MODEL = ARTIFACT["model"]
THRESHOLD = ARTIFACT["threshold"]
FEATURES = ARTIFACT["features"]
DEFAULTS = ARTIFACT["defaults"]
EXPLAINER = shap.TreeExplainer(MODEL)

# If this name stops working, pick a current one from console.groq.com/docs/models
GROQ_MODEL = "openai/gpt-oss-20b"

app = FastAPI(title="Student Dropout Risk API")


class StudentInput(BaseModel):
    data: dict[str, float]


class AdviceInput(BaseModel):
    dropout_probability: float
    at_risk: bool
    top_factors: list[dict]


class BatchInput(BaseModel):
    students: list[dict[str, float | None]]


def build_row(data: dict) -> pd.DataFrame:
    unknown = [k for k in data if k not in FEATURES]
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown features: {unknown}")
    row = DEFAULTS.copy()
    for name, value in data.items():
        row[name] = value
    return pd.DataFrame([row])[FEATURES]


def top_factors(X_row: pd.DataFrame, provided: dict, n: int = 3) -> list[dict]:
    """Top reasons behind the prediction, only for values the user actually entered."""
    shap_values = EXPLAINER(X_row).values[0]
    items = [
        (name, float(X_row[name].iloc[0]), float(v))
        for name, v in zip(FEATURES, shap_values)
        if name in provided
    ]
    items.sort(key=lambda t: abs(t[2]), reverse=True)
    return [
        {
            "feature": name,
            "value": value,
            "effect": "raises risk" if v > 0 else "lowers risk",
            "impact": round(abs(v), 2),
        }
        for name, value, v in items[:n]
    ]


@app.get("/")
def home():
    return {"status": "ok", "features": FEATURES}


@app.post("/predict")
def predict(student: StudentInput):
    X_row = build_row(student.data)
    probability = float(MODEL.predict_proba(X_row)[0, 1])
    return {
        "dropout_probability": round(probability, 3),
        "at_risk": probability >= THRESHOLD,
        "threshold": THRESHOLD,
        "top_factors": top_factors(X_row, student.data),
    }


@app.post("/advice")
def advice(item: AdviceInput):
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not set. Check your .env file.")

    factor_lines = "\n".join(
        f"- {f['feature']} = {f['value']:g} ({f['effect']})" for f in item.top_factors
    )
    system_prompt = (
        "You help academic counselors. You receive a statistical model's dropout-risk "
        "estimate for one student and the main factors behind it. Write exactly 3 short, "
        "practical, kind suggestions the counselor could try. Use only the information "
        "given. Do not invent facts about the student, do not mention gender, and do not "
        "give medical or psychological diagnoses. Remind the counselor in one sentence "
        "that this is a model estimate, not a certainty."
    )
    user_prompt = (
        f"Dropout probability: {item.dropout_probability:.0%}\n"
        f"Flagged as at risk: {'yes' if item.at_risk else 'no'}\n"
        f"Main factors:\n{factor_lines}"
    )

    try:
        client = Groq()  # reads GROQ_API_KEY from the environment
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,
            max_completion_tokens=1000,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}")

    return {"advice": response.choices[0].message.content}


@app.post("/predict_batch")
def predict_batch(batch: BatchInput):
    if not batch.students:
        raise HTTPException(status_code=422, detail="No students provided")
    if len(batch.students) > 5000:
        raise HTTPException(status_code=422, detail="Maximum 5000 students per upload")

    df = pd.DataFrame(batch.students)
    ignored = [c for c in df.columns if c not in FEATURES]
    X = df.reindex(columns=FEATURES).astype(float).fillna(DEFAULTS)
    probabilities = MODEL.predict_proba(X)[:, 1]

    return {
        "probabilities": [round(float(p), 3) for p in probabilities],
        "at_risk": [bool(p >= THRESHOLD) for p in probabilities],
        "threshold": THRESHOLD,
        "ignored_columns": ignored,
    }