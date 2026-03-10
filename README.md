# Customer Churn Prediction (Machine Learning)

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Predicting which customers are likely to leave allows companies to proactively take action to retain them.

This project builds a **machine learning classification model** to predict customer churn using the **Telco Customer Churn dataset**. The project includes data cleaning, exploratory data analysis (EDA), feature engineering, model training, evaluation, and business insights.

The goal is to identify patterns that explain why customers leave and provide actionable recommendations for reducing churn.

---

## Business Problem

Customer acquisition is expensive, and losing customers directly impacts revenue. Businesses want to answer key questions such as:

- Which customers are most likely to churn?
- What factors influence churn behavior?
- How can companies reduce churn and improve retention?

By predicting churn early, companies can design targeted retention strategies.

---

## Dataset

**Telco Customer Churn Dataset**

The dataset contains information about telecom customers and their service usage.

### Key Variables

| Column | Description |
|------|-------------|
| customerID | Unique customer identifier |
| tenure | Number of months the customer has stayed |
| MonthlyCharges | Monthly bill amount |
| TotalCharges | Total amount spent |
| Contract | Contract type |
| InternetService | Internet service provider |
| PaymentMethod | Customer payment method |
| Churn | Target variable (Yes / No) |

Each row represents a **single telecom customer**.

---

## Project Structure

customer-churn-prediction/

│
├── data/
│ └── telco_churn.csv
│
├── charts/
│ ├── churn_distribution.png
│ ├── churn_by_contract.png
│ ├── churn_by_internet_service.png
│ ├── confusion_matrix.png
│ ├── roc_curve.png
│ └── feature_importance.png
│
├── outputs/
│ ├── cleaned_data.csv
│ ├── model_metrics.txt
│ └── predictions_sample.csv
│
├── churn_prediction.py
└── README.md


---

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

Machine learning model used:

- **Logistic Regression**

---

## Project Workflow

### 1. Data Cleaning

Key preprocessing steps:

- Converted `TotalCharges` to numeric format
- Removed missing values
- Encoded the target variable (`Churn`)
- Converted categorical variables using one-hot encoding

Cleaned data was saved for reproducibility.

---

### 2. Exploratory Data Analysis (EDA)

Several visualizations were created to understand customer behavior:

- Churn distribution
- Churn by contract type
- Churn by internet service
- Feature distributions

These charts reveal patterns in churn behavior.

---

### 3. Feature Engineering

Categorical features were converted using **one-hot encoding** to make them usable by machine learning models.

Key predictive features include:

- tenure
- MonthlyCharges
- TotalCharges
- Contract type
- Internet service type
- Payment method

---

### 4. Model Training

The dataset was split into:

- **Training set (80%)**
- **Test set (20%)**

A **Logistic Regression model** was trained to classify customers as:
Churn = 1
No Churn = 0


Feature scaling was applied using **StandardScaler**.

---

### 5. Model Evaluation

The model was evaluated using:

- Accuracy
- ROC-AUC Score
- Confusion Matrix
- Classification Report

Evaluation metrics were saved in the `outputs` folder.

---

## Visualizations

Important charts generated in this project include:

### Churn Distribution
Shows the proportion of customers who churned versus those who stayed.

### Churn by Contract Type
Helps identify which contract types are most prone to churn.

### Confusion Matrix
Displays model prediction accuracy across classes.

### ROC Curve
Evaluates the model’s ability to distinguish between churn and non-churn customers.

### Feature Importance
Highlights the variables most influential in predicting churn.

---

## Key Insights

The analysis reveals several patterns:

- Customers with **month-to-month contracts churn significantly more often**.
- Customers with **higher monthly charges show higher churn probability**.
- Customers with **longer tenure are less likely to churn**.
- Certain service combinations increase churn risk.

---

## Business Recommendations

Based on the analysis:

### Retention Strategy

Encourage customers to switch from **month-to-month contracts to longer-term plans**.

### Pricing Strategy

Review pricing structure for customers with **high monthly charges**.

### Customer Loyalty Programs

Offer incentives to customers with **short tenure** to increase retention.

### Targeted Marketing

Use churn predictions to identify **high-risk customers** and offer retention campaigns.

---

## How to Run the Project


1. Clone the repository
git clone https://github.com/Laoluxx/customer-churn-prediction.git

2. Navigate to the project folder
cd customer-churn-prediction


3. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

4. Run the script
python churn_prediction.py

Charts and outputs will be automatically generated.

## Author
Olaoluwa Lawal, lawalolaoluwa753@gmail.com

Data Analytics Portfolio Project demonstrating:

- Data cleaning
- Exploratory data analysis
- Machine learning classification
- Business insights from predictive analytics