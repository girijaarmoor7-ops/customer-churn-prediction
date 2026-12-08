
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------
# 1. Load saved ML model
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.pkl"

artifacts = joblib.load(MODEL_PATH)

model = artifacts["pipeline"]
threshold = artifacts["threshold"]
features = artifacts["features"]

# -----------------------------
# 2. Page configuration
# -----------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Customer Churn Prediction System")

st.write(
    "Enter customer details below to estimate "
    "the likelihood of customer churn."
)

st.info(
    f"Selected Model: {artifacts['model_name']} | "
    f"Decision Threshold: {threshold:.4f}"
)

# -----------------------------
# 3. Business Analytics Dashboard
# -----------------------------

DATASET_PATH = BASE_DIR / "dataset" / "Telco-Customer-Churn.csv"

@st.cache_data
def load_dataset():
    return pd.read_csv(DATASET_PATH)

df = load_dataset()

total_customers = len(df)
churned_customers = (df["Churn"] == "Yes").sum()
retained_customers = (df["Churn"] == "No").sum()
churn_rate = (churned_customers / total_customers) * 100

st.divider()
st.header("📈 Customer Analytics Dashboard")

# Display key metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Churned Customers", f"{churned_customers:,}")
col3.metric("Retained Customers", f"{retained_customers:,}")
col4.metric("Churn Rate", f"{churn_rate:.2f}%")

# Churn distribution chart
st.subheader("Customer Churn Distribution")

churn_distribution = (
    df["Churn"]
    .value_counts()
    .reindex(["No", "Yes"], fill_value=0)
)

chart_data = pd.DataFrame({
    "Customer Status": ["Retained", "Churned"],
    "Number of Customers": [
        churn_distribution["No"],
        churn_distribution["Yes"]
    ]
})

st.bar_chart(
    chart_data.set_index("Customer Status")
)

# Churn analysis by contract
st.subheader("Churn Analysis by Contract")

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"]
)

contract_churn = contract_churn.rename(
    columns={
        "No": "Retained",
        "Yes": "Churned"
    }
)

st.bar_chart(contract_churn)

# Calculate churn rate for each contract
contract_churn_rate = (
    df.groupby("Contract")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

st.subheader("Churn Rate by Contract")

st.dataframe(
    contract_churn_rate.rename("Churn Rate (%)").round(2)
)

# -----------------------------
# Churn Analysis by Tenure
# -----------------------------

st.subheader("Customer Churn Analysis by Tenure")

# Divide customers into tenure groups
df["Tenure Group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12 Months", "13-24 Months",
            "25-48 Months", "49-72 Months"]
)

# Calculate customer statistics for each group
tenure_analysis = (
    df.groupby("Tenure Group", observed=False)
    .agg(
        Total_Customers=("Churn", "size"),
        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        ),
        Churn_Rate=(
            "Churn",
            lambda x: (x == "Yes").mean() * 100
        )
    )
    .reset_index()
)

# Display churn rate chart
st.subheader("Churn Rate Across Tenure Groups")

st.bar_chart(
    tenure_analysis.set_index("Tenure Group")[["Churn_Rate"]]
)

# Display detailed results
st.subheader("Tenure Group Statistics")

st.dataframe(
    tenure_analysis,
    hide_index=True
)

# -----------------------------
# Churn Analysis by Internet Service
# -----------------------------

st.subheader("Customer Churn by Internet Service")

# Count retained and churned customers
internet_churn = pd.crosstab(
    df["InternetService"],
    df["Churn"]
)

internet_churn = internet_churn.rename(
    columns={
        "No": "Retained",
        "Yes": "Churned"
    }
)

st.bar_chart(internet_churn)

# Calculate churn rate for each internet service
internet_churn_rate = (
    df.groupby("InternetService")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

st.subheader("Churn Rate by Internet Service")

st.dataframe(
    internet_churn_rate.rename("Churn Rate (%)").round(2)
)

# -----------------------------
# Churn Analysis by Payment Method
# -----------------------------

st.subheader("Customer Churn by Payment Method")

payment_churn = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"]
)

payment_churn = payment_churn.rename(
    columns={
        "No": "Retained",
        "Yes": "Churned"
    }
)

st.bar_chart(payment_churn)

# Calculate churn percentage
payment_churn_rate = (
    df.groupby("PaymentMethod")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

st.subheader("Churn Rate by Payment Method")

st.dataframe(
    payment_churn_rate.rename("Churn Rate (%)").round(2)
)

# -----------------------------
# Churn Analysis by Monthly Charges
# -----------------------------

st.subheader("Customer Churn by Monthly Charges")

# Divide customers into monthly charge groups
df["Monthly Charge Group"] = pd.cut(
    df["MonthlyCharges"],
    bins=[0, 35, 70, 105, float("inf")],
    labels=[
        "Low (0-35)",
        "Medium (35-70)",
        "High (70-105)",
        "Very High (105+)"
    ],
    include_lowest=True
)

# Calculate statistics for each group
charges_analysis = (
    df.groupby("Monthly Charge Group", observed=False)
    .agg(
        Total_Customers=("Churn", "size"),
        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        ),
        Churn_Rate=(
            "Churn",
            lambda x: (x == "Yes").mean() * 100
        )
    )
    .reset_index()
)

st.subheader("Churn Rate by Monthly Charge Group")

st.bar_chart(
    charges_analysis.set_index("Monthly Charge Group")[["Churn_Rate"]]
)

st.subheader("Monthly Charges Statistics")

st.dataframe(
    charges_analysis,
    hide_index=True
)

# -----------------------------
# Churn Analysis by Tech Support
# -----------------------------

st.subheader("Customer Churn by Tech Support")

support_churn = pd.crosstab(
    df["TechSupport"],
    df["Churn"]
)

support_churn = support_churn.rename(
    columns={
        "No": "Retained",
        "Yes": "Churned"
    }
)

st.bar_chart(support_churn)

support_churn_rate = (
    df.groupby("TechSupport")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

st.subheader("Churn Rate by Tech Support")

st.dataframe(
    support_churn_rate.rename("Churn Rate (%)").round(2)
)

# Business insight
st.subheader("💡 Business Insight")

st.write(
    f"Out of {total_customers:,} customers, "
    f"{churned_customers:,} customers have churned."
)

st.write(
    f"The overall customer churn rate is {churn_rate:.2f}%."
)

st.divider()

# -----------------------------
# Model Performance Evaluation
# -----------------------------

st.divider()
st.header("🤖 Machine Learning Model Performance")

st.write(
    "Selected Model: Reduced Logistic Regression"
)

st.write(
    "Evaluation is based on the independent test dataset."
)

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", "73.56%")
col2.metric("Precision", "50.18%")
col3.metric("Recall", "76.20%")

col4, col5 = st.columns(2)

col4.metric("F1-Score", "60.51%")
col5.metric("ROC-AUC", "83.40%")

# -----------------------------
# Model Explainability
# -----------------------------

st.divider()
st.header("🔍 Model Explainability")

st.write(
    "The following chart shows which processed features "
    "have the strongest influence on the model's predictions."
)

# Extract feature names and model coefficients
final_pipeline = artifacts["pipeline"]

preprocessor = final_pipeline.named_steps["preprocessor"]
classifier = final_pipeline.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
coefficients = classifier.coef_[0]

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})
# Make feature names easier to read
importance_df["Feature"] = (
    importance_df["Feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
    .str.replace("_", " ", regex=False)
)
# Features associated with increased churn probability
top_positive = (
    importance_df
    .sort_values("Coefficient", ascending=False)
    .head(10)
)

# Features associated with decreased churn probability
top_negative = (
    importance_df
    .sort_values("Coefficient", ascending=True)
    .head(10)
)

st.subheader("Features Associated with Higher Churn")

st.bar_chart(
    top_positive.set_index("Feature")[["Coefficient"]]
)

st.subheader("Features Associated with Lower Churn")

st.bar_chart(
    top_negative.set_index("Feature")[["Coefficient"]]
)

st.caption(
    "Positive coefficients increase predicted churn odds, "
    "while negative coefficients decrease predicted churn odds. "
    "These are model associations, not proof of causation."
)

# Confusion Matrix
st.subheader("Confusion Matrix")

confusion_data = pd.DataFrame(
    [[750, 283], [89, 285]],
    index=["Actual: No Churn", "Actual: Churn"],
    columns=["Predicted: No Churn", "Predicted: Churn"]
)

st.dataframe(confusion_data)

st.caption(
    "The model uses a probability threshold of 0.5345, "
    "selected using validation data."
)

# -----------------------------
# 3. Customer input form
# -----------------------------

with st.form("customer_form"):

    st.subheader("Customer Information")

    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=72,
        value=12
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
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

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    submitted = st.form_submit_button(
        "Predict Customer Churn"
    )

# -----------------------------
# 4. Make prediction
# -----------------------------

if submitted:

    customer_data = {
        "tenure": tenure,
        "InternetService": internet_service,
        "Contract": contract,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "StreamingMovies": streaming_movies,
        "StreamingTV": streaming_tv,
        "OnlineSecurity": online_security,
        "PaymentMethod": payment_method,
        "TechSupport": tech_support,
        "MultipleLines": multiple_lines,
        "PaperlessBilling": paperless_billing,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "Dependents": dependents
    }

    input_df = pd.DataFrame([customer_data])

    # Ensure exact feature order used during training
    input_df = input_df[features]

    probability = model.predict_proba(input_df)[0][1]

    prediction = int(probability >= threshold)

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Churn Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    if prediction == 1:
        st.error(
            "⚠️ High Churn Risk: The model predicts that "
            "this customer may leave."
        )

        st.write(
            "Suggested action: Consider reviewing the "
            "customer's service experience and retention options."
        )

    else:
        st.success(
            "✅ Low Churn Risk: The model predicts that "
            "this customer is less likely to leave."
        )

    st.caption(
        "This is a machine-learning estimate, not a guarantee "
        "of future customer behavior."
    )
