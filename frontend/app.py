import streamlit as st
import requests

#API_URL = "http://127.0.0.1:8000/predict"
API_URL = "http://127.0.0.1:8000/analyze"

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI-Powered Customer Churn Prediction")
st.write(
    "Enter customer details to predict churn probability "
    "and identify customer risk."
)

# Customer information
st.subheader("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)

with col2:
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox(
        "Multiple Lines", ["Yes", "No", "No phone service"]
    )
    internet = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )
    online_security = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )
    online_backup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"]
    )
    device_protection = st.selectbox(
        "Device Protection", ["Yes", "No", "No internet service"]
    )
    tech_support = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )

with col3:
    streaming_tv = st.selectbox(
        "Streaming TV", ["Yes", "No", "No internet service"]
    )
    streaming_movies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No internet service"]
    )
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0
    )


# Feature engineering input
if tenure <= 12:
    tenure_group = "New"
elif tenure <= 24:
    tenure_group = "Growing"
elif tenure <= 48:
    tenure_group = "Established"
else:
    tenure_group = "Loyal"

st.caption(f"Customer lifecycle group: {tenure_group}")

if st.button("Analyze Customer & Generate Retention Strategy", type="primary"):

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "TenureGroup": tenure_group
    }

    try:
        with st.spinner("Analyzing customer and generating AI insights..."):

            response = requests.post(
                API_URL,
                json=customer_data,
                timeout=90
            )

            response.raise_for_status()
            result = response.json()

        # ---------------- ML RESULTS ----------------

        st.divider()
        st.header("📊 Machine Learning Prediction")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Churn Prediction",
                result["prediction"]
            )

        with col2:
            st.metric(
                "Churn Probability",
                f'{result["churn_probability"] * 100:.2f}%'
            )

        with col3:
            st.metric(
                "Risk Level",
                result["risk_level"]
            )

        st.progress(
            min(max(result["churn_probability"], 0.0), 1.0)
        )

        st.caption(
            f'Decision Threshold: {result["threshold"] * 100:.0f}%'
        )

        if result["prediction"] == "Yes":
            st.warning(
                "This customer is predicted to churn. "
                "A retention strategy is recommended."
            )
        else:
            st.success(
                "This customer is predicted to stay. "
                "Preventive retention can help maintain loyalty."
            )

        # ---------------- GENAI RESULTS ----------------

        ai = result["ai_analysis"]

        st.divider()
        st.header("🤖 AI-Powered Retention Analysis")

        st.subheader("🔍 Churn Prediction Explanation")
        st.write(ai["explanation"])

        st.subheader("💡 Retention Recommendations")
        st.write(ai["retention_recommendation"])

        st.subheader("✉️ Personalized Retention Message")
        st.info(ai["retention_message"])

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Please start the backend first."
        )

    except requests.exceptions.Timeout:
        st.error(
            "The analysis is taking too long. "
            "Please try again."
        )

    except requests.exceptions.HTTPError as error:
        try:
            detail = response.json().get("detail", str(error))
        except Exception:
            detail = str(error)

        st.error(f"Analysis failed: {detail}")

    except requests.exceptions.RequestException as error:
        st.error(f"API Error: {error}")

    except (KeyError, ValueError) as error:
        st.error(f"Unexpected API response: {error}")


 
