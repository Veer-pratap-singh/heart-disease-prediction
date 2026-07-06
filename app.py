"""
HEART DISEASE PREDICTION - STREAMLIT DASHBOARD
================================================
Run train_model.py FIRST, then:
    streamlit run app.py
"""

import os
import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction", layout="wide")

OUTPUT_DIR = "outputs"
DATA_DIR = "data"

st.title(" Heart Disease Prediction Dashboard")
st.write(
    "This dashboard compares 6 machine learning models trained to predict "
    "heart disease, and lets you try a live prediction."
)

os.makedirs(DATA_DIR, exist_ok=True)

# SECTION 0: Upload / preview CSV

st.header("0. Upload CSV Data")

uploaded_file = st.file_uploader("Upload a CSV file to add it to the data/ folder", type=["csv"])
if uploaded_file is not None:
    save_path = os.path.join(DATA_DIR, uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"Saved to {save_path}")

existing_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv")]
if existing_files:
    st.write("**CSV files currently in data/:**")
    for fname in existing_files:
        st.write(f"- {fname}")
    selected_file = st.selectbox("Preview a file", existing_files)
    if selected_file:
        preview_df = pd.read_csv(os.path.join(DATA_DIR, selected_file))
        st.dataframe(preview_df.head(20), use_container_width=True)
else:
    st.info("No CSV files in data/ yet. Upload one above.")


# Check training has been done

results_path  = os.path.join(OUTPUT_DIR, "model_results.csv")
model_path    = os.path.join(OUTPUT_DIR, "best_model.pkl")
scaler_path   = os.path.join(OUTPUT_DIR, "scaler.pkl")
name_path     = os.path.join(OUTPUT_DIR, "best_model_name.txt")
features_path = os.path.join(OUTPUT_DIR, "feature_names.pkl")

if not os.path.exists(results_path):
    st.error(
        "No results found yet!\n\n"
        "Please run this in your terminal first:\n\n"
        "`python train_model.py`"
    )
    st.stop()


# SECTION 1: Model comparison

st.header("1. Model Comparison")
results_df = pd.read_csv(results_path)
st.dataframe(results_df, use_container_width=True)
st.subheader("Accuracy by Model")
st.bar_chart(results_df.set_index("Model")["Accuracy"])


# SECTION 2: Cross-validation

cv_path = os.path.join(OUTPUT_DIR, "cv_results.csv")
if os.path.exists(cv_path):
    st.header("2. Cross-Validation Results (5-fold)")
    cv_df = pd.read_csv(cv_path)
    st.dataframe(cv_df, use_container_width=True)


# SECTION 3: Graphs

st.header("3. Graphs")

col1, col2 = st.columns(2)
with col1:
    path = os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
    if os.path.exists(path):
        st.image(path, caption="Correlation Heatmap")
with col2:
    path = os.path.join(OUTPUT_DIR, "boxplot.png")
    if os.path.exists(path):
        st.image(path, caption="Boxplot (after removing outliers)")

path = os.path.join(OUTPUT_DIR, "confusion_matrices.png")
if os.path.exists(path):
    st.image(path, caption="Confusion Matrices - All Models")

path = os.path.join(OUTPUT_DIR, "roc_curve.png")
if os.path.exists(path):
    st.image(path, caption="ROC Curves - All Models")


# SECTION 4: Live prediction

st.header("4. Try a Live Prediction")

if os.path.exists(model_path) and os.path.exists(scaler_path):

    @st.cache_resource
    def load_model_and_scaler():
        return joblib.load(model_path), joblib.load(scaler_path)

    @st.cache_resource
    def load_feature_names():
        if os.path.exists(features_path):
            return joblib.load(features_path)
        return ["age", "sex", "cp", "trestbps", "chol", "fbs",
                "restecg", "thalch", "exang", "oldpeak", "slope", "ca", "thal"]

    model, scaler = load_model_and_scaler()
    feature_names = load_feature_names()

    if os.path.exists(name_path):
        with open(name_path) as f:
            best_model_name = f.read().strip()
    else:
        best_model_name = "Unknown Model"

    st.write(f"Using the best model: **{best_model_name}**")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age       = st.number_input("Age", 1, 120, 50)
            sex       = st.selectbox("Sex", ["Male", "Female"])
            cp_label  = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-Anginal", "Asymptomatic"])
            trestbps  = st.number_input("Resting Blood Pressure (mmHg)", 80, 220, 120)
            chol      = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)

        with col2:
            fbs_label     = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
            restecg_label = st.selectbox("Resting ECG Result", ["Normal", "ST-T Abnormality", "LV Hypertrophy"])
            thalch        = st.number_input("Max Heart Rate Achieved", 60, 220, 150)
            exang_label   = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
            oldpeak       = st.number_input("ST Depression (oldpeak)", 0.0, 10.0, 1.0, step=0.1)

        with col3:
            slope_label = st.selectbox("Slope of ST Segment", ["Upsloping", "Flat", "Downsloping"])
            ca          = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
            thal_label  = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversable Defect"])

        submitted = st.form_submit_button("Predict")

    if submitted:
        # Encode inputs exactly as train_model.py did
        sex_enc     = 1 if sex == "Male" else 0
        cp_enc      = {"Typical Angina": 0, "Atypical Angina": 1, "Non-Anginal": 2, "Asymptomatic": 3}[cp_label]
        fbs_enc     = 1 if fbs_label == "Yes" else 0
        restecg_enc = {"Normal": 0, "ST-T Abnormality": 1, "LV Hypertrophy": 2}[restecg_label]
        exang_enc   = 1 if exang_label == "Yes" else 0
        slope_enc   = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}[slope_label]
        thal_enc    = {"Normal": 1, "Fixed Defect": 2, "Reversable Defect": 3}[thal_label]

        input_dict = {
            "age": age, "sex": sex_enc, "cp": cp_enc,
            "trestbps": trestbps, "chol": chol, "fbs": fbs_enc,
            "restecg": restecg_enc, "thalch": thalch, "exang": exang_enc,
            "oldpeak": oldpeak, "slope": slope_enc, "ca": ca, "thal": thal_enc,
        }

        input_data = pd.DataFrame([input_dict])[feature_names]

        try:
            input_scaled = scaler.transform(input_data)
            prediction   = model.predict(input_scaled)[0]
            probability  = model.predict_proba(input_scaled)[0][1]

            if prediction == 1:
                st.error(f" Prediction: Heart Disease Likely ({probability * 100:.1f}% probability)")
            else:
                st.success(f"Prediction: Heart Disease Unlikely ({(1 - probability) * 100:.1f}% probability)")
        except Exception as e:
            st.error(f"Error during prediction: {e}")

else:
    st.warning("No saved model found. Run `python train_model.py` first.")
