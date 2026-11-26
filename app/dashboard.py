import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Student Dropout Risk", page_icon="🎓")
st.title("🎓 Student Dropout Risk Predictor")
st.caption("Early-warning tool using first-semester data only")

col1, col2 = st.columns(2)

with col1:
    enrolled = st.slider("1st sem: units enrolled", 0, 20, 6)
    approved = st.slider("1st sem: units approved", 0, enrolled, min(5, enrolled))
    grade = st.slider("1st sem: average grade (0-20)", 0.0, 20.0, 12.0, 0.5)

with col2:
    age = st.number_input("Age at enrollment", 17, 70, 20)
    fees_paid = st.checkbox("Tuition fees up to date", value=True)
    scholarship = st.checkbox("Scholarship holder")
    debtor = st.checkbox("Debtor")

if st.button("Predict risk", type="primary"):
    payload = {
        "data": {
            "Curricular units 1st sem (enrolled)": enrolled,
            "Curricular units 1st sem (approved)": approved,
            "Curricular units 1st sem (grade)": grade,
            "Age at enrollment": age,
            "Tuition fees up to date": int(fees_paid),
            "Scholarship holder": int(scholarship),
            "Debtor": int(debtor),
        }
    }
    try:
        result = requests.post(API_URL, json=payload, timeout=10).json()
        prob = result["dropout_probability"]

        st.metric("Dropout probability", f"{prob:.1%}")
        st.progress(min(prob, 1.0))

        if result["at_risk"]:
            st.error("⚠️ At risk: this student should be followed up early.")
        else:
            st.success("✅ Low risk based on the current data.")
    except requests.exceptions.ConnectionError:
        st.warning("Can't reach the API. Is uvicorn still running?")