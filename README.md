# Customer Churn Prediction and Retention Analysis

## Project Overview

Customer Churn Prediction is a machine learning project that identifies customers who are more likely to leave a telecommunications company.

The project uses customer information, service details, contract types and billing information to predict churn and provide useful business insights.

## Objectives

- Analyze customer churn patterns.
- Identify factors associated with customer churn.
- Build and evaluate machine learning models.
- Predict customer churn using customer details.
- Support customer retention decisions through analytics.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib
- Jupyter Notebook

## Dataset

**Dataset:** IBM Telco Customer Churn Dataset

- Original records: 7,043
- Records after cleaning: 7,032
- Original features: 20 input features after removing customer ID
- Target variable: Churn

The dataset contains customer demographics, services, contract information, payment methods and billing details.

## Project Features

### 1. Exploratory Data Analysis
- Customer churn distribution
- Customer and service analysis
- Data cleaning and preprocessing

### 2. Business Analytics Dashboard
- Total customers and churned customers
- Overall churn rate
- Churn by contract type
- Churn by tenure
- Churn by internet service
- Churn by payment method
- Churn by monthly charges
- Churn by technical support

### 3. Machine Learning
- Logistic Regression
- Reduced Logistic Regression
- Random Forest
- Tuned Random Forest
- Model comparison and threshold optimization

### 4. Model Explainability
- Feature coefficient analysis
- Features associated with higher churn
- Features associated with lower churn

### 5. Customer Churn Prediction
- Interactive Streamlit application
- Customer information input form
- Estimated churn probability
- Churn risk classification
- Suggested retention action

## Selected Model

**Reduced Logistic Regression**

The selected model uses 15 input features after feature selection.

### Model Evaluation

| Metric | Test Result |
|---|---:|
| Accuracy | 73.56% |
| Precision | 50.18% |
| Recall | 76.20% |
| F1-Score | 60.51% |
| ROC-AUC | 83.40% |

The probability threshold was selected using validation data.

## Project Structure

```text
Customer_Churn_Prediction/
│
├── dataset/
│   └── Telco-Customer-Churn.csv
│
├── notebooks/
│   └── customer_churn_analysis.ipynb
│
├── models/
│   └── customer_churn_model.pkl
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── final_model_metrics.csv
│   └── model_comparison.csv
│
├── app.py
├── predict_churn.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/girijaarmoor7-ops/customer-churn-prediction.git
```

### 2. Open the project folder

```bash
cd customer-churn-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your web browser.

## Future Enhancements

- Add more machine learning algorithms.
- Improve model performance through hyperparameter tuning.
- Add customer segmentation.
- Develop advanced retention recommendation strategies.
- Deploy the application online.

## Disclaimer

The churn probability is a machine learning estimate based on the available dataset. It does not guarantee future customer behavior.

## Author

Developed as a machine learning project focused on customer churn prediction and retention analysis.
