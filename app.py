
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import json
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Team GridPulse",
    page_icon="⚡",
    layout="wide"
)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("⚡ Team GridPulse")
st.subheader("Next-Day Peak Demand Recognition")

st.write(
    "An AI-powered system for recognizing next-day "
    "peak electricity demand in buildings."
)

# --------------------------------------------------
# MODEL AND CONFIGURATION PATHS
# --------------------------------------------------

MODEL_PATH = "Team_GridPulse_Weighted_CNN.keras"
CONFIG_PATH = "preprocessing_config.json"

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "latest_prediction" not in st.session_state:
    st.session_state.latest_prediction = None


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

try:

    with open(CONFIG_PATH, "r") as file:
        config = json.load(file)

    model = load_model()

    sequence_length = config["sequence_length"]

    if sequence_length != 7:
        st.error(
            f"This application expects 7 days, "
            f"but the model requires {sequence_length} days."
        )
        st.stop()

    st.success(
        "CNN model and configuration loaded successfully!"
    )

    # --------------------------------------------------
    # PROJECT OVERVIEW
    # --------------------------------------------------

    st.divider()

    st.header("📊 Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "AI Model",
        "Weighted CNN"
    )

    col2.metric(
        "Input Sequence",
        "7 Days"
    )

    col3.metric(
        "Input Shape",
        str(config["input_shape"])
    )

    col4.metric(
        "Prediction Type",
        "Binary"
    )

    st.divider()

    # --------------------------------------------------
    # ELECTRICITY DEMAND INPUT
    # --------------------------------------------------

    st.header("⚡ Peak Demand Prediction")

    st.write(
        "Enter electricity demand values for the previous "
        "seven days to predict next-day peak demand."
    )

    values = []

    left, right = st.columns(2)

    with left:

        for i in range(4):

            value = st.number_input(
                f"Day {i + 1} Electricity Demand",
                min_value=0.0,
                value=200000.0,
                step=1000.0,
                key=f"demand_{i + 1}"
            )

            values.append(value)

    with right:

        for i in range(4, 7):

            value = st.number_input(
                f"Day {i + 1} Electricity Demand",
                min_value=0.0,
                value=200000.0,
                step=1000.0,
                key=f"demand_{i + 1}"
            )

            values.append(value)

    st.divider()

    # --------------------------------------------------
    # DEMAND TREND CHART
    # --------------------------------------------------

    st.header("📈 Recent Electricity Demand")

    chart_data = pd.DataFrame({
        "Day": [f"Day {i}" for i in range(1, 8)],
        "Electricity Demand": values
    })

    st.line_chart(
        chart_data.set_index("Day"),
        use_container_width=True
    )

    # --------------------------------------------------
    # DEMAND SUMMARY
    # --------------------------------------------------

    st.header("📋 Demand Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Demand",
        f"{np.mean(values):,.0f}"
    )

    col2.metric(
        "Highest Demand",
        f"{np.max(values):,.0f}"
    )

    col3.metric(
        "Lowest Demand",
        f"{np.min(values):,.0f}"
    )

    st.divider()

    # --------------------------------------------------
    # PREDICTION GUIDE
    # --------------------------------------------------

    st.header("📖 Prediction Guide")

    threshold = float(config["prediction_threshold"])

    col1, col2 = st.columns(2)

    col1.success(
        f"Below {threshold * 100:.0f}% — Normal Demand"
    )

    col2.error(
        f"{threshold * 100:.0f}% or above — Peak Demand"
    )

    # --------------------------------------------------
    # PREDICTION BUTTON
    # --------------------------------------------------

    if st.button(
        "⚡ Predict Next-Day Demand",
        use_container_width=True,
        type="primary"
    ):

        input_data = np.array(
            values,
            dtype=np.float32
        ).reshape(1, 7, 1)

        mean = np.asarray(
            config["scaler_mean"],
            dtype=np.float32
        )

        scale = np.asarray(
            config["scaler_scale"],
            dtype=np.float32
        )

        if np.any(scale == 0):
            st.error("Invalid scaler configuration.")
            st.stop()

        # Standardization
        input_data = (input_data - mean) / scale

        # Model prediction
        prediction = model.predict(
            input_data,
            verbose=0
        )

        probability = float(
            np.asarray(prediction).reshape(-1)[0]
        )

        if not 0 <= probability <= 1:
            st.error(
                "Model output is outside the probability range."
            )
            st.stop()

        # Classification
        if probability >= threshold:
            result = "Peak Demand"
        else:
            result = "Normal Demand"

        # Save latest prediction
        prediction_record = {
            "Date & Time": datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            ),
            "Average Demand": round(
                float(np.mean(values)), 2
            ),
            "Peak Probability (%)": round(
                probability * 100, 2
            ),
            "Prediction": result
        }

        st.session_state.latest_prediction = {
            "probability": probability,
            "result": result
        }

        st.session_state.prediction_history.append(
            prediction_record
        )

    # --------------------------------------------------
    # PREDICTION RESULT
    # --------------------------------------------------

    if st.session_state.latest_prediction is not None:

        probability = st.session_state.latest_prediction[
            "probability"
        ]

        result = st.session_state.latest_prediction[
            "result"
        ]

        st.divider()

        st.header("🎯 Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric(
            "Peak Demand Probability",
            f"{probability * 100:.2f}%"
        )

        col2.metric(
            "Prediction",
            result
        )

        st.write("Peak Demand Risk Level")

        st.progress(
            min(max(probability, 0.0), 1.0)
        )

        if result == "Peak Demand":

            st.error(
                "⚠️ Peak Demand Expected Tomorrow"
            )

        else:

            st.success(
                "Normal Demand Expected Tomorrow"
            )

    # --------------------------------------------------
    # PREDICTION HISTORY
    # --------------------------------------------------

    st.divider()

    st.header("📚 Prediction History")

    if st.session_state.prediction_history:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # Download history
        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Prediction History",
            data=csv_data,
            file_name="GridPulse_Prediction_History.csv",
            mime="text/csv"
        )

        # Clear history
        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []

            st.session_state.latest_prediction = None

            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Make your first prediction to see the history."
        )

    # --------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------

    st.divider()

    st.header("🧠 Model Information")

    st.markdown("""
    **Model:** Class-Weighted Convolutional Neural Network

    **Framework:** TensorFlow / Keras

    **Input:** Previous 7 days of electricity demand

    **Output:** Next-day peak-demand probability

    **Classification:** Binary Classification

    **Preprocessing:** StandardScaler parameters saved in
    `preprocessing_config.json`
    """)

    # --------------------------------------------------
    # DATASET INFORMATION
    # --------------------------------------------------

    st.divider()

    st.header("📁 Dataset Information")

    st.markdown("""
    **Dataset:** Building Data Genome Project 2

    **Purpose:** Building electricity demand analysis
    and next-day peak-demand recognition.

    **Project Team:** Team GridPulse
    """)

    # --------------------------------------------------
    # FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "⚡ Team GridPulse | AI-Based Next-Day "
        "Peak Electricity Demand Recognition"
    )

except Exception as e:

    st.error(
        f"Unable to load model or configuration: {e}"
    )
