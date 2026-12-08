
import joblib
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD THE TRAINED MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.pkl"

try:
    artifacts = joblib.load(MODEL_PATH)

    pipeline = artifacts["pipeline"]
    threshold = artifacts["threshold"]
    features = artifacts["features"]

    print("\n==========================================")
    print("       CUSTOMER CHURN PREDICTION SYSTEM")
    print("==========================================")
    print("Model loaded successfully!")
    print("Selected Model:", artifacts["model_name"])
    print(f"Selected Threshold: {threshold:.4f}")

except FileNotFoundError:
    print("Error: Model file not found!")
    print("Please check the models folder.")
    raise SystemExit


# ==========================================
# 2. INPUT VALIDATION FUNCTIONS
# ==========================================

def get_number(prompt, minimum=None, maximum=None):
    while True:
        try:
            value = input(prompt).strip()

            if value == "":
                print("Input cannot be empty. Please try again.")
                continue

            number = float(value)

            if minimum is not None and number < minimum:
                print(f"Value must be at least {minimum}.")
                continue

            if maximum is not None and number > maximum:
                print(f"Value must not exceed {maximum}.")
                continue

            return number

        except ValueError:
            print("Please enter a valid number.")


def get_category(prompt, valid_values):
    while True:
        value = input(prompt).strip()

        if value == "":
            print("Input cannot be empty. Please try again.")
            continue

        # Match input without case sensitivity
        for option in valid_values:
            if value.lower() == option.lower():
                return option

        print("Invalid choice. Please enter one of:")
        print(", ".join(valid_values))


# ==========================================
# 3. COLLECT CUSTOMER DETAILS
# ==========================================

def collect_customer_details():

    print("\nEnter Customer Details")
    print("------------------------------------------")

    customer = {}

    customer["tenure"] = get_number(
        "Tenure (months, 0-72): ", 0, 72
    )

    customer["InternetService"] = get_category(
        "Internet Service (DSL/Fiber optic/No): ",
        ["DSL", "Fiber optic", "No"]
    )

    customer["Contract"] = get_category(
        "Contract (Month-to-month/One year/Two year): ",
        ["Month-to-month", "One year", "Two year"]
    )

    customer["MonthlyCharges"] = get_number(
        "Monthly Charges: ", 0
    )

    customer["TotalCharges"] = get_number(
        "Total Charges: ", 0
    )

    customer["StreamingMovies"] = get_category(
        "Streaming Movies (Yes/No/No internet service): ",
        ["Yes", "No", "No internet service"]
    )

    customer["StreamingTV"] = get_category(
        "Streaming TV (Yes/No/No internet service): ",
        ["Yes", "No", "No internet service"]
    )

    customer["OnlineSecurity"] = get_category(
        "Online Security (Yes/No/No internet service): ",
        ["Yes", "No", "No internet service"]
    )

    customer["PaymentMethod"] = get_category(
        "Payment Method: ",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    customer["TechSupport"] = get_category(
        "Tech Support (Yes/No/No internet service): ",
        ["Yes", "No", "No internet service"]
    )

    customer["MultipleLines"] = get_category(
        "Multiple Lines (Yes/No/No phone service): ",
        ["Yes", "No", "No phone service"]
    )

    customer["PaperlessBilling"] = get_category(
        "Paperless Billing (Yes/No): ",
        ["Yes", "No"]
    )

    customer["OnlineBackup"] = get_category(
        "Online Backup (Yes/No/No internet service): ",
        ["Yes", "No", "No internet service"]
    )

    customer["DeviceProtection"] = get_category(
        "Device Protection (Yes/No/No internet service): ",
        ["Yes", "No", "No internet service"]
    )

    customer["Dependents"] = get_category(
        "Dependents (Yes/No): ",
        ["Yes", "No"]
    )

    return customer


# ==========================================
# 4. PREDICT CUSTOMER CHURN
# ==========================================

def predict_churn(customer):

    customer_df = pd.DataFrame([customer])

    # Maintain the exact feature order
    customer_df = customer_df[features]

    probability = pipeline.predict_proba(
        customer_df
    )[0][1]

    if probability >= threshold:
        prediction = "Churn"
        message = "Customer is predicted as likely to leave."
    else:
        prediction = "No Churn"
        message = "Customer is predicted as likely to stay."

    return probability, prediction, message


# ==========================================
# 5. DISPLAY RESULTS
# ==========================================

def display_result(probability, prediction, message):

    print("\n==========================================")
    print("             PREDICTION RESULT")
    print("==========================================")

    print(f"Churn Probability : {probability * 100:.2f}%")
    print(f"Selected Threshold: {threshold * 100:.2f}%")
    print(f"Prediction        : {prediction}")

    print("------------------------------------------")
    print(message)
    print("==========================================")


# ==========================================
# 6. MAIN PROGRAM
# ==========================================

def main():

    try:
        customer = collect_customer_details()

        probability, prediction, message = predict_churn(
            customer
        )

        display_result(
            probability,
            prediction,
            message
        )

    except KeyboardInterrupt:
        print("\n\nPrediction cancelled by user.")


if __name__ == "__main__":
    main()
