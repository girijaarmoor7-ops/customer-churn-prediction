# Customer Churn Prediction and Retention Analysis

An end-to-end Machine Learning project that predicts customer churn, analyzes customer behavior, and provides business insights to support customer retention strategies.

## 🚀 Live Application

**Try the application here:**

[Customer Churn Prediction – Live Demo](https://girijaarmoor7-ops-customer-churn-prediction-app-ugmo9f.streamlit.app/)

## 📌 Project Overview

Customer Churn Prediction is a machine learning project designed to identify telecommunications customers who are more likely to discontinue their services.

The system analyzes customer demographics, service subscriptions, contract information, and billing details to estimate churn probability.

It combines machine learning, exploratory data analysis, business analytics, and an interactive Streamlit application to support data-driven customer retention decisions.

## 🎯 Objectives

- Analyze customer churn patterns.
- Identify factors associated with customer churn.
- Develop and evaluate machine learning models.
- Predict customer churn using customer information.
- Provide business insights to support customer retention decisions.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web application |
| Joblib | Model serialization |
| Jupyter Notebook | Data analysis and experimentation |

## 📊 Dataset

**Dataset:** IBM Telco Customer Churn Dataset

- Original records: 7,043
- Records after cleaning: 7,032
- Input features: 20 before feature selection
- Target variable: `Churn`

The dataset includes customer demographics, subscribed services, contract types, payment methods, and billing information.
## 🖥️ Application Screenshots

### 1. Main Dashboard
![Customer Churn Dashboard](screenshots/dashboard.png)

### 2. Customer Churn Analysis
![Churn Analysis](screenshots/churn_analysis.png)

### 3. Customer Behaviour Analysis
![Customer Behaviour Analysis](screenshots/customer_behaviour.png)

### 4. Model Performance
![Model Performance](screenshots/model_performance.png)

### 5. Customer Churn Prediction
![Churn Prediction](screenshots/prediction.png)
## ✨ Project Features

### 1. Exploratory Data Analysis (EDA)
- Customer churn distribution.
- Customer demographics and service analysis.
- Data cleaning and preprocessing.
- Identification of important churn patterns.

### 2. Business Analytics Dashboard
- Total customers and churned customers.
- Overall customer churn rate.
- Churn analysis by contract type.
- Churn analysis by customer tenure.
- Churn analysis by internet service.
- Churn analysis by payment method.
- Churn analysis by monthly charges.
- Churn analysis by technical support.

### 3. Machine Learning Models
The following models were developed and evaluated:

- Logistic Regression
- Reduced Logistic Regression
- Random Forest
- Tuned Random Forest

Model comparison and probability threshold optimization were performed to improve churn detection.

### 4. Model Explainability
- Feature coefficient analysis.
- Identification of features associated with higher churn.
- Identification of features associated with lower churn.

### 5. Customer Churn Prediction
- Interactive customer information form.
- Estimated churn probability.
- Churn risk classification.
- Suggested customer retention actions.

## 🤖 Selected Machine Learning Model

**Reduced Logistic Regression**

The Reduced Logistic Regression model was selected after comparing multiple machine learning approaches.

- Selected features: 15
- Probability threshold: Optimized using validation data.
- Evaluation: Performed on test data.

### Model Performance

| Evaluation Metric | Test Result |
|---|---:|
| Accuracy | 73.56% |
| Precision | 50.18% |
| Recall | 76.20% |
| F1-Score | 60.51% |
| ROC-AUC | 83.40% |

The model achieved a ROC-AUC score of 83.40%, indicating its ability to distinguish between customers who churn and those who do not.

## 📁 Project Structure

```text
customer-churn-prediction/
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

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/girijaarmoor7-ops/customer-churn-prediction.git
```

### 2. Navigate to the project directory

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

The application will open in your default web browser.

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud** and connected to the GitHub repository.

**Live Application:**  
https://girijaarmoor7-ops-customer-churn-prediction-app-ugmo9f.streamlit.app/

## 🔮 Future Enhancements

- Explore additional machine learning algorithms.
- Improve model performance through further experimentation.
- Introduce customer segmentation.
- Develop more advanced retention recommendation strategies.
- Enhance dashboard visualizations and reporting.

## ⚠️ Disclaimer

The churn probability is a machine learning estimate based on historical customer data. It does not guarantee future customer behavior.

## 👩‍💻 Author

Developed as a Machine Learning project focused on Customer Churn Prediction and Retention Analysis.

**GitHub Repository:**  
https://github.com/girijaarmoor7-ops/customer-churn-prediction

**Live Project:**  
https://girijaarmoor7-ops-customer-churn-prediction-app-ugmo9f.streamlit.app/
