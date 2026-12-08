
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path

import numpy as np
import pandas as pd
import joblib


# ----------------------------------
# File paths
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "employment_random_forest.pkl"

PREPROCESSING_PATH = (
    BASE_DIR / "employment_preprocessing_objects.pkl"
)


# ----------------------------------
# Feature definitions
# ----------------------------------

columns_to_keep = [
    "Sex",
    "MaritalDesc",
    "RaceDesc",
    "Salary",
    "Department",
    "Position",
    "PerformanceScore",
    "DaysLateLast30",
    "Absences",
    "EmploymentStatus"
]

target = "EmploymentStatus"

numeric_features = [
    "Salary",
    "DaysLateLast30",
    "Absences"
]

categorical_features = [
    "Sex",
    "MaritalDesc",
    "RaceDesc",
    "Department",
    "Position",
    "PerformanceScore"
]

feature_columns = numeric_features + categorical_features


# ----------------------------------
# Load trained model
# ----------------------------------

model = joblib.load(MODEL_PATH)

preprocessing_objects = joblib.load(
    PREPROCESSING_PATH
)

encoder = preprocessing_objects["encoder"]

# Use the feature definitions saved during preprocessing
numeric_features = list(
    preprocessing_objects["numeric_features"]
)

categorical_features = list(
    preprocessing_objects["categorical_features"]
)


# ----------------------------------
# Initialize FastAPI
# ----------------------------------

app = FastAPI(
    title="HR Employment Prediction API",
    description="Random Forest Employee Employment Prediction",
    version="1.0"
)


# ----------------------------------
# CORS configuration
# ----------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ----------------------------------
# Request format
# ----------------------------------

class EmployeeInput(BaseModel):
    features: dict


# ----------------------------------
# Home endpoint
# ----------------------------------

@app.get("/")
def home():

    return {
        "message": "HR Employment Prediction API is running"
    }


# ----------------------------------
# Health check
# ----------------------------------

@app.get("/health")
def health():

    return {
        "status": "online",
        "model": "Random Forest",
        "target": target,
        "features": len(numeric_features) + len(
            categorical_features
        )
    }


# ----------------------------------
# Prediction endpoint
# ----------------------------------

@app.post("/predict")
def predict(employee: EmployeeInput):

    try:

        # Convert input into DataFrame
        input_df = pd.DataFrame(
            [employee.features]
        )

        # Check required columns
        required_features = (
            numeric_features + categorical_features
        )

        missing_features = [
            feature for feature in required_features
            if feature not in input_df.columns
        ]

        if missing_features:

            raise HTTPException(
                status_code=422,
                detail=f"Missing features: {missing_features}"
            )

        # Arrange columns in training order
        numeric_df = input_df[numeric_features]

        categorical_df = input_df[categorical_features]

        # Convert numeric features
        numeric_df = numeric_df.astype(float)

        # One-hot encode categorical variables
        categorical_encoded = encoder.transform(
            categorical_df
        )

        # Combine numerical and categorical features
        X_input = np.concatenate(
            [
                numeric_df.to_numpy(),
                categorical_encoded
            ],
            axis=1
        )

        # Make prediction
        prediction = model.predict(X_input)[0]

        # Get prediction probabilities
        probabilities = model.predict_proba(
            X_input
        )[0]

        # Map probabilities to class labels
        probability_results = {
            str(label): float(probability)
            for label, probability in zip(
                model.classes_,
                probabilities
            )
        }

        return {
            "prediction": str(prediction),
            "probabilities": probability_results
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
