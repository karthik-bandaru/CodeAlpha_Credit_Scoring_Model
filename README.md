# Credit Scoring Model

## 📌 Project Overview

This project is a Machine Learning-based Credit Scoring Model System developed as part of the CodeAlpha Machine Learning Internship.

The system predicts whether a loan applicant is a **Good Risk** or **Bad Risk** based on demographic and financial information using classification algorithms.

A Streamlit web application is provided for real-time predictions.

---

## 🎯 Objective

To predict an individual's creditworthiness using historical financial and personal information.

---

## 📂 Dataset

- German Credit Dataset
- 1000 customer records
- Binary Classification
    - Good Risk
    - Bad Risk

### Features Used

- Age
- Sex
- Job
- Housing
- Saving Accounts
- Checking Account
- Credit Amount
- Duration
- Purpose

---

## 🛠 Data Preprocessing

- Removed unnecessary columns
- Handled missing values
- Exploratory Data Analysis (EDA)
- Feature Engineering
- One-Hot Encoding
- Label Encoding
- Standard Scaling

---

## ✨ Feature Engineering

Two new features were created:

- Monthly Payment = Credit Amount / Duration
- Credit Age Ratio = Credit Amount / Age

These features improved the model's understanding of customer repayment capacity.

---

## 🤖 Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest

---

## 📊 Model Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix

Random Forest achieved the best overall performance and was selected as the final model.

---

## 🏆 Best Model

Random Forest Classifier

Performance:

- Accuracy : 77.5%
- Precision : 78.79%
- Recall : 92.86%
- F1 Score : 85.25%
- ROC-AUC : 73.03%

---

## 💻 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

---

## 📁 Project Structure

```text
Credit_Scoring_Model/
│
├── app.py
├── credit_risk_model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
│
├── notebook/
│   └── credit_risk_prediction.ipynb
│
├── dataset/
│   └── german_credit.csv
```

---

## ▶️ Run the Project

### Clone Repository

```bash
git clone https://github.com/karthik-bandaru/CodeAlpha_Credit_Scoring_Model.git
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Streamlit App

```bash
streamlit run app.py
```

---

## 📷 Application

The Streamlit application allows users to:

- Enter customer information
- Predict Credit Risk
- Display prediction confidence

---

## 👨‍💻 Author

**Bandaru Karthikeya**

B.Tech in Computer Science and Engineering Student

CodeAlpha Machine Learning Intern
