import pandas as pd
import joblib

from pathlib import Path
from genai.service import generate_churn_analysis
from fastapi import HTTPException
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"

# Load saved model bundle
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
threshold = bundle["threshold"]

yes_index = list(model.classes_).index("Yes")


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn using Machine Learning",
    version="1.0"
)


# Input validation
class CustomerData(BaseModel):

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)

    Partner: str
    Dependents: str

    tenure: int = Field(ge=0, le=72)

    PhoneService: str
    MultipleLines: str

    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str

    Contract: str
    PaperlessBilling: str
    PaymentMethod: str

    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": bundle["model_name"]
    }


@app.post("/predict")
def predict_churn(customer: CustomerData):

    try:

        # Convert input into DataFrame
        customer_df = pd.DataFrame([customer.model_dump()])

        # Generate TenureGroup feature
        customer_df["TenureGroup"] = pd.cut(
            customer_df["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["New", "Growing", "Established", "Loyal"]
        )

        # Predict churn probability
        churn_probability = model.predict_proba(
            customer_df
        )[0][yes_index]

        # Apply saved threshold
        prediction = (
            "Yes"
            if churn_probability >= threshold
            else "No"
        )

        # Assign risk level
        if churn_probability >= 0.70:
            risk_level = "High"

        elif churn_probability >= threshold:
            risk_level = "Medium"

        else:
            risk_level = "Low"

        return {
            "prediction": prediction,
            "churn_probability": round(
                float(churn_probability), 4
            ),
            "threshold": threshold,
            "risk_level": risk_level
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@app.post("/analyze")
def analyze_customer(customer: CustomerData):

    try:
        # 1. Customer data -> DataFrame
        customer_df = pd.DataFrame([customer.model_dump()])

        # 2. Feature engineering
        customer_df["TenureGroup"] = pd.cut(
            customer_df["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["New", "Growing", "Established", "Loyal"]
        )

        # 3. ML prediction
        probability = float(
            model.predict_proba(customer_df)[0][yes_index]
        )

        prediction = (
            "Yes" if probability >= threshold else "No"
        )

        # 4. Risk level
        if probability >= 0.70:
            risk_level = "High"
        elif probability >= threshold:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        # 5. Add derived feature to customer data for GenAI
        customer_data = customer.model_dump()
        customer_data["TenureGroup"] = str(
            customer_df["TenureGroup"].iloc[0]
        )

        # 6. GenAI analysis
        ai_analysis = generate_churn_analysis(
            customer_data=customer_data,
            prediction=prediction,
            probability=round(probability, 4),
            threshold=threshold
        )

        # 7. Combined response
        return {
            "prediction": prediction,
            "churn_probability": round(probability, 4),
            "threshold": threshold,
            "risk_level": risk_level,
            "ai_analysis": ai_analysis
        }

    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Customer analysis failed: {str(e)}"
        )
