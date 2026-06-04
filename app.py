import streamlit as st
import joblib
import warnings

warnings.filterwarnings("ignore")

# Page Configuration
st.set_page_config(
    page_title="NLP Prediction App",
    page_icon="🧠",
    layout="centered"
)

# Load Model and BOW Vectorizer
@st.cache_resource
def load_artifacts():
    artifacts = joblib.load("NLP_casestudy_files.pkl")
    return artifacts

artifacts = load_artifacts()

# Load trained model
model = artifacts["model"]

# Load Bag of Words vectorizer
if "bow" in artifacts:
    vectorizer = artifacts["bow"]

elif "vectorizer" in artifacts:
    vectorizer = artifacts["vectorizer"]

else:
    st.error("No vectorizer found in PKL file")
    st.stop()

# App Title
st.title("🧠 NLP Text Classification App")

st.write("Enter text below for prediction.")

# User Input
user_text = st.text_area("Enter Text")

# Prediction
if st.button("Predict"):

    if user_text.strip() == "":
        st.warning("Please enter some text.")

    else:
        # Convert text using Bag of Words
        transformed_text = vectorizer.transform([user_text])

        # Predict output
        prediction = model.predict(transformed_text)

        # Display result
        st.success(f"Prediction: {prediction[0]}")