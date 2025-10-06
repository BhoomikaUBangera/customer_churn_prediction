# app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

st.title(" Customer Churn Prediction App")

st.write("""
Upload your Telco Customer Churn dataset or use a sample one.
The app trains a model (Decision Tree, Random Forest, or XGBoost)
and predicts whether a customer is likely to churn.
""")

# File upload
uploaded_file = st.file_uploader("📂 Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("File uploaded successfully!")
else:
    st.info("Using sample dataset...")
    df = pd.read_csv("D:/Customer_churn_prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv")

st.subheader(" Data Preview")
st.dataframe(df.head())

# Data preprocessing
st.subheader(" Data Preprocessing")

# Remove spaces from column names
df.columns = df.columns.str.strip()

# Replace spaces in TotalCharges and convert to numeric
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')
    df["TotalCharges"].fillna(df["TotalCharges"].mean(), inplace=True)

# Encode categorical variables
le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

# Split data
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Handle class imbalance
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# Model selection
st.subheader(" Model Selection")
model_choice = st.selectbox("Select Model", ["Decision Tree", "Random Forest", "XGBoost"])

if model_choice == "Decision Tree":
    model = DecisionTreeClassifier(random_state=42)
elif model_choice == "Random Forest":
    model = RandomForestClassifier(random_state=42)
else:
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')

# Train model
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Metrics
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

st.metric(" Accuracy", f"{acc*100:.2f}%")
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

# Confusion matrix heatmap
st.subheader("Confusion Matrix")
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
st.pyplot(fig)

# Save model
with open("churn_model.pkl", "wb") as f:
    pickle.dump(model, f)

st.success("Model trained and saved as 'churn_model.pkl'")

# Prediction section
st.subheader(" Predict Customer Churn")

with st.form("prediction_form"):
    input_data = {}
    for col in X.columns:
        val = st.text_input(f"{col}", "0")
        input_data[col] = float(val)
    submitted = st.form_submit_button("Predict")

if submitted:
    new_df = pd.DataFrame([input_data])
    pred = model.predict(new_df)[0]
    result = "Churn" if pred == 1 else "No Churn"
    st.success(f"Prediction: **{result}**")

st.caption("Built using Streamlit")
