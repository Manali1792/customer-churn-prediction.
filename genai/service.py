import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from genai.schemas import ChurnAnalysis

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in environment variables")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    api_key=api_key
)

structured_llm = llm.with_structured_output(ChurnAnalysis)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a professional customer retention analyst.

        Analyze the customer churn prediction provided by an ML model.

        Rules:
        1. Treat the ML prediction and probability as authoritative.
        2. Never change or invent the prediction or probability.
        3. Explain the result using only the provided customer information.
        4. Give practical and realistic retention recommendations.
        5. Generate a polite and personalized retention message.
        6. Never claim that a customer has definitely decided to leave.
        7. Do not invent discounts, offers or company policies.
        8. If churn prediction is No, provide preventive retention suggestions.
        """
    ),
    (
        "human",
        """
        Customer Information:
        {customer_data}

        ML Prediction: {prediction}
        Churn Probability: {probability}
        Decision Threshold: {threshold}

        Generate the structured churn analysis.
        """
    )
])

analysis_chain = prompt | structured_llm

def generate_churn_analysis(
    customer_data,
    prediction,
    probability,
    threshold
):

    result = analysis_chain.invoke({
        "customer_data": customer_data,
        "prediction": prediction,
        "probability": probability,
        "threshold": threshold
    })

    return result.model_dump()
