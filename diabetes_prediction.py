import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# Title
st.title("Diabetes Prediction System")
st.write("Machine Learning based Diabetes Prediction using Streamlit")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("diabetes.csv")

data = load_data()

# Split features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions for report
y_pred = model.predict(X_test)

# Sidebar inputs
st.sidebar.header("Enter Patient Details")

pregnancies = st.sidebar.number_input("Pregnancies", 0, 20)
glucose = st.sidebar.number_input("Glucose Level", 0, 200)
blood_pressure = st.sidebar.number_input("Blood Pressure", 0, 150)
skin_thickness = st.sidebar.number_input("Skin Thickness", 0, 100)
insulin = st.sidebar.number_input("Insulin", 0, 900)
bmi = st.sidebar.number_input("BMI", 0.0, 70.0)
dpf = st.sidebar.number_input("Diabetes Pedigree Function", 0.0, 3.0)
age = st.sidebar.number_input("Age", 1, 120)

# Prediction button
if st.sidebar.button("Predict"):
    input_data = np.array([[pregnancies, glucose, blood_pressure,
                             skin_thickness, insulin, bmi, dpf, age]])
    
    input_scaled = scaler.transform(input_data)
    result = model.predict(input_scaled)

    if result[0] == 1:
        st.error("The person is likely **Diabetic**")
    else:
        st.success("The person is **Not Diabetic**")

# Model performance
st.subheader("Model Performance")

accuracy = accuracy_score(y_test, y_pred)
st.write(f"**Accuracy:** {accuracy * 100:.2f}%")

# Classification Report
st.subheader("Classification Report")

report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df)
