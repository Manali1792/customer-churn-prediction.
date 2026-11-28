from pydantic import BaseModel, Field

class ChurnAnalysis(BaseModel):

    explanation: str = Field(
        description="Explain why the ML model predicts this churn result."
    )

    retention_recommendation: str = Field(
        description="Practical actions to retain this customer."
    )

    retention_message: str = Field(
        description="Personalized, professional retention message for the customer."
    )
