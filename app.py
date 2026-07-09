import os
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config.config import Config
from src.pipeline.prediction_pipeline import PredictionPipeline


st.set_page_config(
    page_title="Spam Email Detection",
    page_icon="mail",
    layout="wide",
)


@st.cache_resource
def get_pipeline() -> PredictionPipeline:
    """Load the prediction pipeline once per Streamlit session."""
    return PredictionPipeline(load_models=True)


def build_single_prediction_report(email_text: str, result: dict[str, object]) -> pd.DataFrame:
    """Build a downloadable one-row report for a single prediction."""
    return pd.DataFrame(
        [
            {
                "Input": email_text,
                "Prediction": result["prediction"],
                "Confidence": result.get("confidence"),
                "RawPrediction": result.get("raw_prediction"),
            }
        ]
    )


try:
    pipeline = get_pipeline()
except Exception as exc:
    st.error("The prediction pipeline could not be loaded. Check configured model artifacts.")
    with st.expander("Error details"):
        st.write(str(exc))
    st.stop()

config = Config()

st.title("Spam Email Detection")
st.caption("Classify single emails or batch-process MBOX archives with a TF-IDF + SVM model.")

with st.sidebar:
    st.header("Model")
    st.write("Algorithm: Support Vector Machine")
    st.write("Features: TF-IDF")
    st.write("Labels: Spam / Ham")
    st.divider()
    st.header("Artifacts")
    st.code(str(config.model_path))
    st.code(str(config.feature_path))
    st.divider()
    st.header("Dataset")
    st.write("Default training file")
    st.code(str(config.training_data_path))

tab_single, tab_batch = st.tabs(["Single Email", "Batch MBOX Processing"])

with tab_single:
    st.subheader("Single Email Classification")
    email_text = st.text_area(
        "Email content",
        height=220,
        placeholder="Paste an email message here...",
    )

    if st.button("Classify Email", type="primary"):
        if not email_text.strip():
            st.warning("Please enter email text before classification.")
        else:
            with st.spinner("Analyzing email..."):
                try:
                    result = pipeline.predict_single_email(email_text)
                    prediction = str(result["prediction"])
                    confidence = result.get("confidence")

                    col_prediction, col_confidence, col_raw = st.columns(3)
                    col_prediction.metric("Prediction", prediction)
                    col_confidence.metric(
                        "Confidence",
                        "Unavailable" if confidence is None else f"{float(confidence):.1f}%",
                    )
                    col_raw.metric("Raw label", str(result.get("raw_prediction")))

                    if prediction == "Spam":
                        st.error("This email is classified as spam.")
                    else:
                        st.success("This email is classified as ham.")

                    report = build_single_prediction_report(email_text, result)
                    st.download_button(
                        label="Download prediction report",
                        data=report.to_csv(index=False).encode("utf-8"),
                        file_name=f"single_prediction_{int(time.time())}.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error("Email classification failed.")
                    with st.expander("Error details"):
                        st.write(str(exc))

with tab_batch:
    st.subheader("Batch MBOX Processing")
    uploaded_file = st.file_uploader("Upload an MBOX file", type=["mbox", "txt"])

    if uploaded_file is not None:
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        st.caption(f"Uploaded file size: {file_size_mb:.2f} MB")

        if st.button("Process File", type="primary"):
            with st.spinner("Processing mailbox..."):
                tmp_path: str | None = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mbox") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name

                    df = pipeline.predict_mbox_file(tmp_path)

                    total_count = len(df)
                    spam_count = len(df[df["Prediction"] == "Spam"])
                    ham_count = len(df[df["Prediction"] == "Ham"])
                    spam_rate = 0.0 if total_count == 0 else (spam_count / total_count) * 100

                    col_total, col_spam, col_ham, col_rate = st.columns(4)
                    col_total.metric("Total emails", total_count)
                    col_spam.metric("Spam", spam_count)
                    col_ham.metric("Ham", ham_count)
                    col_rate.metric("Spam rate", f"{spam_rate:.1f}%")

                    preview_columns = [
                        column
                        for column in ["Time", "Subject", "Prediction", "Category", "Direction"]
                        if column in df.columns
                    ]
                    st.dataframe(df[preview_columns].head(25), use_container_width=True)

                    csv = df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download full batch report",
                        data=csv,
                        file_name=f"predictions_{int(time.time())}.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error("MBOX processing failed.")
                    with st.expander("Error details"):
                        st.write(str(exc))
                finally:
                    if tmp_path and Path(tmp_path).exists():
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
