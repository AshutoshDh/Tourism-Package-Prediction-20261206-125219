import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
model = joblib.load(model_path)

st.title("Wellness Tourism Package Purchase Prediction")
st.write("""
This app predicts whether a customer is likely to purchase the **Wellness Tourism Package**.
Enter the customer details and interaction data below to get a prediction.
""")

# Customer details
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", 18, 100, 35)
    type_of_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.number_input("Monthly Income", 1000.0, 100000.0, 23000.0, 500.0)
with col2:
    num_person = st.number_input("Number of Persons Visiting", 1, 10, 3)
    num_children = st.number_input("Number of Children (below 5) Visiting", 0, 5, 1)
    property_star = st.selectbox("Preferred Property Star", [3, 4, 5])
    num_trips = st.number_input("Number of Trips per Year", 0, 30, 3)
    passport = st.selectbox("Has Passport", [0, 1], format_func=lambda v: "Yes" if v else "No")
    own_car = st.selectbox("Owns Car", [0, 1], format_func=lambda v: "Yes" if v else "No")

# Customer interaction data
st.subheader("Sales Interaction")
col3, col4 = st.columns(2)
with col3:
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    pitch_score = st.slider("Pitch Satisfaction Score", 1, 5, 3)
with col4:
    followups = st.number_input("Number of Follow-ups", 0, 10, 3)
    duration = st.number_input("Duration of Pitch (minutes)", 0, 120, 15)

# Save the inputs into a dataframe (column names match training data)
input_data = pd.DataFrame([{
    "Age": age, "TypeofContact": type_of_contact, "CityTier": city_tier,
    "DurationOfPitch": duration, "Occupation": occupation, "Gender": gender,
    "NumberOfPersonVisiting": num_person, "NumberOfFollowups": followups,
    "ProductPitched": product_pitched, "PreferredPropertyStar": property_star,
    "MaritalStatus": marital_status, "NumberOfTrips": num_trips, "Passport": passport,
    "PitchSatisfactionScore": pitch_score, "OwnCar": own_car,
    "NumberOfChildrenVisiting": num_children, "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

if st.button("Predict Purchase"):
    proba = model.predict_proba(input_data)[0, 1]
    prediction = int(proba >= 0.5)  # same threshold used during evaluation
    st.subheader("Prediction Result:")
    if prediction == 1:
        st.success(f"Likely to purchase the package (probability {proba:.2f})")
    else:
        st.warning(f"Unlikely to purchase the package (probability {proba:.2f})")
    st.dataframe(input_data)
