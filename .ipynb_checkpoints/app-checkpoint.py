import streamlit as st
import pandas as pd
import joblib

model = joblib.load("credit_risk_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(
    page_title="Credit Risk Prediction",
    layout="centered"
)

st.title("Credit Risk Prediction System")

st.markdown("""
This application predicts whether a customer is a **Good Risk** or **Bad Risk**
based on financial and demographic information using a trained Random Forest model.
""")
st.sidebar.title("About")

st.sidebar.info("""
Machine Learning Project

Algorithm Used:
- Logistic Regression
- Decision Tree
- Random Forest (Best Model)

Dataset:
German Credit Dataset
""")
age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=30
)

job = st.selectbox(
    "Job",
    [0,1,2,3]
)

credit_amount = st.number_input(
    "Credit Amount",
    min_value=100,
    value=5000
)

duration = st.number_input(
    "Duration",
    min_value=1,
    value=24
)

sex = st.selectbox(
    "Sex",
    ["male", "female"]
)

housing = st.selectbox(
    "Housing",
    ["own", "rent", "free"]
)

saving_account = st.selectbox(
    "Saving Account",
    ["little", "moderate", "quite rich", "rich"]
)

checking_account = st.selectbox(
    "Checking Account",
    ["little", "moderate", "rich"]
)

purpose = st.selectbox(
    "Purpose",
    [
        "car",
        "domestic appliances",
        "education",
        "furniture/equipment",
        "radio/TV",
        "repairs",
        "vacation/others"
    ]
)

predict_button = st.button("Predict")

if predict_button:
    
    monthly_payment = credit_amount / duration

    credit_age_ratio = credit_amount / age

    input_data = {

        "Age": age,
        "Job": job,
        "Credit amount": credit_amount,
        "Duration": duration,

        "Monthly_Payment": monthly_payment,
        "Credit_Age_Ratio": credit_age_ratio,

        "Sex_male": 1 if sex == "male" else 0,

        "Housing_own": 1 if housing == "own" else 0,
        "Housing_rent": 1 if housing == "rent" else 0,

        "Saving accounts_little": 1 if saving_account == "little" else 0,

        "Saving accounts_moderate": 1 if saving_account == "moderate" else 0,
        
        "Saving accounts_quite rich": 1 if saving_account == "quite rich" else 0,
        
        "Saving accounts_rich": 1 if saving_account == "rich" else 0,

        "Checking account_little": 1 if checking_account == "little" else 0,

        "Checking account_moderate": 1 if checking_account == "moderate" else 0,

        "Checking account_rich": 1 if checking_account == "rich" else 0,

        "Purpose_car": 1 if purpose == "car" else 0,

        "Purpose_domestic appliances": 1 if purpose == "domestic appliances" else 0,
        
        "Purpose_education": 1 if purpose == "education" else 0,
        
        "Purpose_furniture/equipment": 1 if purpose == "furniture/equipment" else 0,
        
        "Purpose_radio/TV": 1 if purpose == "radio/TV" else 0,
        
        "Purpose_repairs": 1 if purpose == "repairs" else 0,
        
        "Purpose_vacation/others": 1 if purpose == "vacation/others" else 0
    }

    st.write(input_data)

    input_df = pd.DataFrame([input_data])

    st.write(input_df)

    numeric_cols = [
    "Age",
    "Credit amount",
    "Duration",
    "Monthly_Payment",
    "Credit_Age_Ratio" ]
    
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])
    
    st.write("After scaling the Input data : ")
    st.write(input_df)

    prediction = model.predict(input_df)[0]

    # st.write("Prediction Value:", prediction)

    probability = model.predict_proba(input_df)[0]

    # st.write("Predicted probability : ",probability)

    st.subheader("Prediction Probabilities")

    st.write(
        {
            "Bad Risk": f"{probability[0]*100:.2f}%",
            "Good Risk": f"{probability[1]*100:.2f}%"
        }
    )

    if prediction == 1:

        st.success(f"✅ Good Risk\n\nConfidence: {probability[1]*100:.2f}%")

    else:

        st.error(f"❌ Bad Risk\n\nConfidence: {probability[0]*100:.2f}%")