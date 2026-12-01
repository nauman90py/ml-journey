import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import PassengerInput, PredictionResponse

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "titanic_v1.joblib"
METADATA_PATH = BASE_DIR / "artifacts" / "metadata.json"

pipeline = joblib.load(MODEL_PATH)
metadata = json.loads(METADATA_PATH.read_text()) 

app = FastAPI(
    title='Titanic Survival Prediction API', 
    version=metadata['model_version']
    )

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_version": metadata["model_version"],
        "test_accuracy": metadata["test_accuracy"]
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(passenger: PassengerInput):
    try:
        input_df = pd.DataFrame([passenger.model_dump()])
        pred = int(pipeline.predict(input_df)[0])
        prob = float(pipeline.predict_proba(input_df)[0][1])

        return PredictionResponse(
            survived=bool(pred),
            prediction_label="Survived" if pred == 1 else "Did not survive",
            survival_probability=round(prob, 4),
            model_version=metadata["model_version"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))