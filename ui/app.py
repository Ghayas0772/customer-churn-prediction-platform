
import os
import requests
import streamlit as st
import plotly.graph_objects as go

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

# Local FastAPI address.
# We will make this configurable for Docker Compose later.
API_URL = os.getenv("API_URL", "http://localhost:8000")

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .dashboard-title {
        font-size: 32px;
        font-weight: 700;
        color: #172B4D;
    }

    .dashboard-subtitle {
        font-size: 16px;
        color: #64748B;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:
    st.title("📊 Churn Intelligence")
    st.caption("Customer Analytics Platform")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Predict Churn",
            "About the Model"
        ]
    )

    st.divider()

    st.caption("Customer Churn MLOps Project")
    st.caption("Powered by Python, ML and FastAPI")

# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.markdown(
    '<div class="dashboard-title">'
    'Customer Churn Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Predict customer churn and support data-driven '
    'retention decisions.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ==================================================
# PAGE 1: DASHBOARD
# ==================================================

if page == "Dashboard":

    st.subheader("Platform Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Prediction Engine", "Available")

    with col2:
        st.metric("Backend", "FastAPI")

    with col3:
        st.metric("ML Model", "Logistic Regression")

    st.info(
        "Welcome to the Customer Churn Intelligence Platform. "
        "Select Predict Churn to evaluate a customer."
    )

# ==================================================
# PAGE 2: PREDICT CHURN
# ==================================================

elif page == "Predict Churn":

    st.subheader("Customer Churn Prediction")

    st.write(
        "Enter customer information below and submit it "
        "to the Machine Learning prediction service."
    )

    # ----------------------------------------------
    # CUSTOMER INPUT FORM
    # ----------------------------------------------

    with st.form("customer_prediction_form"):

        st.markdown("### 1. Customer Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

        with col2:
            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col3:
            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=72,
                value=12,
                step=1
            )

        col1, col2 = st.columns(2)

        with col1:
            partner = st.selectbox("Partner", ["Yes", "No"])

        with col2:
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        st.divider()

        st.markdown("### 2. Services Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

        with col2:
            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["No", "Yes", "No internet service"]
            )

        with col3:
            online_backup = st.selectbox(
                "Online Backup",
                ["No", "Yes", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["No", "Yes", "No internet service"]
            )

        col1, col2, col3 = st.columns(3)

        with col1:
            tech_support = st.selectbox(
                "Tech Support",
                ["No", "Yes", "No internet service"]
            )

        with col2:
            streaming_tv = st.selectbox(
                "Streaming TV",
                ["No", "Yes", "No internet service"]
            )

        with col3:
            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["No", "Yes", "No internet service"]
            )

        st.divider()

        st.markdown("### 3. Contract and Billing Information")

        col1, col2 = st.columns(2)

        with col1:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        with col2:
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        col1, col2 = st.columns(2)

        with col1:
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=200.0,
                value=85.0,
                step=1.0
            )

        with col2:
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=10000.0,
                value=1020.0,
                step=10.0
            )

        st.divider()

        # Clicking this button submits the form.
        predict_button = st.form_submit_button(
            "Predict Churn",
            type="primary",
            use_container_width=True
        )

    # ----------------------------------------------
    # SEND CUSTOMER DATA TO FASTAPI
    # ----------------------------------------------

    if predict_button:

        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }

        with st.spinner("Connecting to prediction service..."):

            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    json=customer_data,
                    timeout=30
                )

                response.raise_for_status()

                result = response.json()

                # ----------------------------------
                # DISPLAY PREDICTION
                # ----------------------------------

                st.divider()
                st.subheader("Prediction Results")

                probability = result["churn_probability"]
                prediction = result["prediction_label"]
                threshold = result["classification_threshold"]

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Churn Probability",
                        f"{probability * 100:.2f}%"
                    )

                with col2:
                    st.metric(
                        "Prediction",
                        prediction
                    )

                with col3:
                    st.metric(
                        "Classification Threshold",
                        f"{threshold * 100:.0f}%"
                    )

		
                # ----------------------------------
                # CHURN PROBABILITY GAUGE
                # ----------------------------------

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={
                            "suffix": "%",
                            "font": {"size": 36}
                        },
                        title={
                            "text": "Customer Churn Probability"
                        },
                        gauge={
                            "axis": {
                                "range": [0, 100],
                                "ticksuffix": "%"
                            },
                            "bar": {
                                "color": "#2563EB"
                            },
                            "steps": [
                                {
                                    "range": [0, 30],
                                    "color": "#DCFCE7"
                                },
                                {
                                    "range": [30, 100],
                                    "color": "#FEE2E2"
                                }
                            ],
                            "threshold": {
                                "line": {
                                    "color": "#DC2626",
                                    "width": 4
                                },
                                "thickness": 0.8,
                                "value": threshold * 100
                            }
                        }
                    )
                )

                gauge.update_layout(
                    height=350,
                    margin={
                        "l": 30,
                        "r": 30,
                        "t": 70,
                        "b": 20
                    }
                )

                st.plotly_chart(
                    gauge,
                    use_container_width=True
                )
		

                if result["prediction"] == 1:
                    st.warning(
                        "The model classifies this customer "
                        "as likely to churn."
                    )
                else:
                    st.success(
                        "The model classifies this customer "
                        "as unlikely to churn."
                    )

                st.caption(
                    "This is a model-estimated probability, "
                    "not a guarantee of customer behavior."
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to FastAPI. "
                    "Please check that the backend is running."
                )

            except requests.exceptions.Timeout:
                st.error(
                    "The prediction service took too long to respond."
                )

            except requests.exceptions.HTTPError as error:
                st.error(
                    f"FastAPI returned an HTTP error: {error}"
                )

            except (KeyError, ValueError):
                st.error(
                    "The prediction service returned an "
                    "unexpected response."
                )

# ==================================================
# PAGE 3: ABOUT THE MODEL
# ==================================================

elif page == "About the Model":

    st.subheader("About the Machine Learning Model")

    st.write(
        "This platform uses a trained Logistic Regression "
        "model to estimate customer churn probability."
    )

    st.write(
        "The model is served through FastAPI. "
        "Streamlit provides the customer-facing interface."
    )

    st.info(
        "The current classification threshold is 0.30. "
        "Model evaluation metrics are exploratory and provisional."
    )
