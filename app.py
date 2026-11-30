
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Income Insights | Census ML",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

FEATURES = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
]

CATEGORICAL = [
    "workclass", "education", "marital_status", "occupation",
    "relationship", "race", "sex", "native_country",
]

NUMERIC = [
    "age", "fnlwgt", "education_num",
    "capital_gain", "capital_loss", "hours_per_week",
]

# ---------------- STYLING ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f5f8ff 0%, #eef4fb 100%);
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}
[data-testid="stSidebar"] {
    background: #101827;
}
[data-testid="stSidebar"] * {
    color: #f1f5f9;
}
.hero {
    padding: 30px;
    border-radius: 22px;
    background: linear-gradient(120deg, #101827, #203b5d);
    color: white;
    margin-bottom: 24px;
}
.hero h1 {
    color: white;
    font-size: 2.3rem;
    margin-bottom: 8px;
}
.hero p {
    color: #cbd5e1;
    font-size: 1.05rem;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #dfe7f2;
    box-shadow: 0 4px 16px rgba(20, 40, 70, .05);
}
.metric-label {
    color: #64748b;
    font-size: .9rem;
}
.metric-value {
    color: #172b4d;
    font-size: 1.65rem;
    font-weight: 700;
    margin-top: 6px;
}
.section-note {
    color: #64748b;
    font-size: .9rem;
}
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD SAVED FILES ----------------
@st.cache_resource(
    show_spinner="Loading the model... the first run trains it, which takes about a minute."
)
def load_artifacts():
    model_path = BASE_DIR / "model.pkl"
    encoder_path = BASE_DIR / "encoders.pkl"

    if not model_path.exists():
        # model.pkl is too large for GitHub, so train it on the first run.
        # trainmodel.py saves both model.pkl and encoders.pkl.
        import runpy
        runpy.run_path(str(BASE_DIR / "trainmodel.py"))

    if not encoder_path.exists():
        raise FileNotFoundError(
            "encoders.pkl is missing. Save the fitted LabelEncoders "
            "from trainmodel.py before running this app."
        )

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(encoder_path, "rb") as f:
        encoders = pickle.load(f)

    return model, encoders


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 📊 INCOME INSIGHTS")
    st.caption("Census Analytics Platform")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["🏠 Overview", "🔮 Predict Income", "📂 Dataset Explorer", "ℹ️ About"],
    )

    st.divider()
    st.markdown("### Project Team")
    st.write("**Harshita Singh**")
    st.write("**Angel Lakra**")
    st.caption("Machine Learning Project")
    st.divider()
    st.caption("Built with Python · Scikit-learn · Streamlit")


# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>Income Insights</h1>
    <p>Income Class Prediction from Census Attributes</p>
    <p>Explore census data and estimate an income category using a trained
    Random Forest classifier.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- NAVIGATION PAGES ----------------
if page == "🏠 Overview":
    st.subheader("Project Overview")
    st.write(
        "This application uses demographic and employment-related census "
        "attributes to predict whether a person's recorded income category "
        "is <=50K or >50K in the Adult Census dataset."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Prediction Classes</div>
            <div class="metric-value">2 Classes</div>
            <p>≤50K and >50K</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Input Attributes</div>
            <div class="metric-value">14 Features</div>
            <p>Census and employment data</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Classifier</div>
            <div class="metric-value">Random Forest</div>
            <p>Saved trained model</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.info(
        "Start with Predict Income to enter an individual's attributes "
        "and view the model output."
    )

    st.subheader("How it works")
    st.markdown("""
    1. Enter census attributes.
    2. Apply the same categorical encoders used during model training.
    3. Generate a prediction using the saved classifier.
    4. Review the predicted category and model probability, when available.
    """)

elif page == "🔮 Predict Income":
    st.subheader("Income Prediction")
    st.write("Enter the details below and select Predict.")

    try:
        model, encoders = load_artifacts()
    except Exception as e:
        st.error(f"Model setup incomplete: {e}")
        st.warning(
            "The encoders must come from the same training process as model.pkl. "
            "Do not create new encoders independently."
        )
        st.stop()

    with st.form("income_prediction_form"):
        st.markdown("#### Personal Information")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", 17, 100, 30)

        with col2:
            sex = st.selectbox(
                "Sex", list(encoders["sex"].classes_)
            )

        with col3:
            race = st.selectbox(
                "Race", list(encoders["race"].classes_)
            )

        st.markdown("#### Education & Employment")
        col1, col2, col3 = st.columns(3)

        with col1:
            workclass = st.selectbox(
                "Workclass", list(encoders["workclass"].classes_)
            )
            education = st.selectbox(
                "Education", list(encoders["education"].classes_)
            )

        with col2:
            education_num = st.number_input(
                "Education Number", 1, 16, 10
            )
            occupation = st.selectbox(
                "Occupation", list(encoders["occupation"].classes_)
            )

        with col3:
            marital_status = st.selectbox(
                "Marital Status",
                list(encoders["marital_status"].classes_),
            )
            relationship = st.selectbox(
                "Relationship",
                list(encoders["relationship"].classes_),
            )

        st.markdown("#### Financial & Other Details")
        col1, col2, col3 = st.columns(3)

        with col1:
            fnlwgt = st.number_input(
                "Final Weight (fnlwgt)", min_value=1, value=100000
            )
            capital_gain = st.number_input(
                "Capital Gain", min_value=0, value=0
            )

        with col2:
            capital_loss = st.number_input(
                "Capital Loss", min_value=0, value=0
            )
            hours_per_week = st.number_input(
                "Hours Per Week", 1, 99, 40
            )

        with col3:
            native_country = st.selectbox(
                "Native Country",
                list(encoders["native_country"].classes_),
            )

        submitted = st.form_submit_button(
            "🔮 Predict Income", width="stretch"
        )

    if submitted:
        raw_values = {
            "age": age,
            "workclass": workclass,
            "fnlwgt": fnlwgt,
            "education": education,
            "education_num": education_num,
            "marital_status": marital_status,
            "occupation": occupation,
            "relationship": relationship,
            "race": race,
            "sex": sex,
            "capital_gain": capital_gain,
            "capital_loss": capital_loss,
            "hours_per_week": hours_per_week,
            "native_country": native_country,
        }

        try:
            encoded_values = {}

            for feature in FEATURES:
                value = raw_values[feature]

                if feature in CATEGORICAL:
                    encoded_values[feature] = int(
                        encoders[feature].transform([value])[0]
                    )
                else:
                    encoded_values[feature] = value

            input_df = pd.DataFrame(
                [[encoded_values[f] for f in FEATURES]],
                columns=FEATURES,
            )

            prediction = model.predict(input_df)[0]

            # Use the saved target encoder if available.
            target_encoder = encoders.get("income")
            if target_encoder is not None:
                predicted_label = target_encoder.inverse_transform(
                    [int(prediction)]
                )[0]
            else:
                predicted_label = str(prediction)

            st.divider()
            st.subheader("Prediction Result")

            if str(predicted_label).strip().rstrip(".") == ">50K":
                st.success("Predicted income category: >50K")
            elif str(predicted_label).strip().rstrip(".") == "<=50K":
                st.info("Predicted income category: <=50K")
            else:
                st.metric("Encoded Model Output", str(predicted_label))
                st.caption(
                    "Check the saved income encoder if you expect income labels."
                )

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                class_values = list(model.classes_)
                probability_df = pd.DataFrame({
                    "Encoded class": class_values,
                    "Probability (%)": [
                        round(float(p) * 100, 2) for p in probabilities
                    ],
                })

                if target_encoder is not None:
                    probability_df["Income Category"] = [
                        target_encoder.inverse_transform([int(c)])[0]
                        for c in class_values
                    ]

                st.markdown("#### Model Probability")
                st.dataframe(probability_df, hide_index=True, width="stretch")
                st.caption(
                    "These are model probabilities, not a guarantee of a person's actual income."
                )

            with st.expander("View encoded model input"):
                st.dataframe(input_df, hide_index=True, width="stretch")

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.caption(
                "Ensure the saved encoders, feature order and model match "
                "the training pipeline."
            )

elif page == "📂 Dataset Explorer":
    st.subheader("Dataset Explorer")
    dataset_path = BASE_DIR / "data" / "adult.data"

    if dataset_path.exists():
        cols = FEATURES + ["income"]

        try:
            df = pd.read_csv(
                dataset_path,
                header=None,
                names=cols,
                skipinitialspace=True,
                na_values="?",
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Rows", f"{len(df):,}")
            c2.metric("Columns", len(df.columns))
            c3.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")

            st.markdown("#### Preview")
            st.dataframe(df.head(100), width="stretch")

            st.markdown("#### Income Distribution")
            counts = df["income"].value_counts(dropna=False)
            st.bar_chart(counts)

            st.download_button(
                "Download dataset preview as CSV",
                data=df.head(1000).to_csv(index=False).encode("utf-8"),
                file_name="adult_dataset_preview.csv",
                mime="text/csv",
            )

        except Exception as e:
            st.error(f"Could not read dataset: {e}")
    else:
        st.warning("Dataset not found at data/adult.data.")

elif page == "ℹ️ About":
    st.subheader("About the Project")
    st.write(
        "Income Class Prediction from Census Attributes is a machine-learning "
        "project based on the Adult Census dataset."
    )

    st.markdown("#### Project Team")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Harshita Singh")
        st.write("Project Team Member")

    with col2:
        st.markdown("### Angel Lakra")
        st.write("Project Team Member")

    st.markdown("#### Technology Stack")
    st.write(
        "Python · Pandas · Scikit-learn · Random Forest · Streamlit"
    )

    st.caption(
        "Predictions are estimates from a machine-learning model. "
        "They should not be used as the sole basis for decisions about individuals."
    )

st.divider()
st.caption(
    "Income Insights | Developed by Harshita Singh & Angel Lakra"
)
