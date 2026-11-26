import json

import pandas as pd
import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="Student Dropout Risk", page_icon="🎓", layout="wide")
st.title("🎓 Student Dropout Risk Predictor")
st.caption("Early-warning tool using first-semester data only")

tab_single, tab_batch = st.tabs(["Single student", "Batch upload"])

# ---------------------------------------------------------------- single student
with tab_single:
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
            r = requests.post(f"{API}/predict", json=payload, timeout=30)
            r.raise_for_status()
            st.session_state["result"] = r.json()
            st.session_state.pop("advice", None)
        except requests.exceptions.RequestException as e:
            st.warning(f"Can't get a prediction. Is uvicorn running? ({e})")

    result = st.session_state.get("result")
    if result:
        prob = result["dropout_probability"]
        st.metric("Dropout probability", f"{prob:.1%}")
        st.progress(min(prob, 1.0))

        if result["at_risk"]:
            st.error("⚠️ At risk: this student should be followed up early.")
        else:
            st.success("✅ Low risk based on the current data.")

        st.subheader("Main reasons")
        for f in result["top_factors"]:
            icon = "🔺" if f["effect"] == "raises risk" else "🔻"
            st.write(f"{icon} **{f['feature']}** = {f['value']:g} → {f['effect']}")

        if st.button("💬 Get counselor advice (AI)"):
            with st.spinner("Writing suggestions..."):
                try:
                    r = requests.post(
                        f"{API}/advice",
                        json={
                            "dropout_probability": result["dropout_probability"],
                            "at_risk": result["at_risk"],
                            "top_factors": result["top_factors"],
                        },
                        timeout=60,
                    )
                    if r.ok:
                        st.session_state["advice"] = r.json()["advice"]
                    else:
                        st.session_state["advice"] = None
                        st.warning(r.json().get("detail", "Advice request failed."))
                except requests.exceptions.RequestException as e:
                    st.warning(f"Advice request failed: {e}")

        if st.session_state.get("advice"):
            st.info(st.session_state["advice"])
            st.caption("AI-generated suggestions based on a model estimate. Use your own judgment.")

# ---------------------------------------------------------------- batch upload
with tab_batch:
    st.write(
        "Upload a CSV with one student per row. Column names must match the model's "
        "feature names (download the template to see them). Missing columns are filled "
        "with typical values."
    )

    template = pd.DataFrame(
        {
            "Student ID": ["S001", "S002"],
            "Curricular units 1st sem (enrolled)": [6, 6],
            "Curricular units 1st sem (approved)": [5, 1],
            "Curricular units 1st sem (grade)": [12.5, 8.0],
            "Age at enrollment": [19, 27],
            "Tuition fees up to date": [1, 0],
            "Scholarship holder": [0, 0],
            "Debtor": [0, 1],
        }
    )
    st.download_button("Download CSV template", template.to_csv(index=False), "template.csv", "text/csv")

    file = st.file_uploader("Upload your CSV", type="csv")

    if file is not None:
        df = pd.read_csv(file)
        st.write(f"{len(df)} students loaded")

        if st.button("Score all students", type="primary"):
            numeric = df.select_dtypes("number")
            records = json.loads(numeric.to_json(orient="records"))  # NaN becomes null
            try:
                r = requests.post(f"{API}/predict_batch", json={"students": records}, timeout=120)
                if r.ok:
                    data = r.json()
                    out = df.copy()
                    out["dropout_probability"] = data["probabilities"]
                    out["at_risk"] = data["at_risk"]
                    out = out.sort_values("dropout_probability", ascending=False)
                    st.session_state["batch_out"] = out
                    st.session_state["batch_ignored"] = data["ignored_columns"]
                else:
                    st.warning(r.json().get("detail", "Batch request failed."))
            except requests.exceptions.RequestException as e:
                st.warning(f"Batch request failed: {e}")

    out = st.session_state.get("batch_out")
    if out is not None:
        c1, c2 = st.columns(2)
        c1.metric("Students scored", len(out))
        c2.metric("Flagged at risk", int(out["at_risk"].sum()))

        ignored = st.session_state.get("batch_ignored")
        if ignored:
            st.caption(f"Columns not used by the model: {', '.join(ignored)}")

        st.subheader("Who to contact first")
        st.dataframe(out)
        st.download_button(
            "Download ranked results",
            out.to_csv(index=False),
            "ranked_students.csv",
            "text/csv",
        )