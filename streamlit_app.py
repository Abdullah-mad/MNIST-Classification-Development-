import requests
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="MNIST Digit Predictor",
    page_icon="🔢",
    layout="centered",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

    .stApp {
        background:
            radial-gradient(circle at 15% 20%, rgba(56, 189, 248, 0.32), transparent 28%),
            radial-gradient(circle at 85% 18%, rgba(192, 132, 252, 0.32), transparent 26%),
            radial-gradient(circle at 50% 85%, rgba(34, 211, 238, 0.22), transparent 34%),
            linear-gradient(135deg, #030712 0%, #0b1022 28%, #121a33 58%, #0f172a 100%);
        color: #f8fafc;
        animation: ambientShift 16s ease-in-out infinite alternate;
    }

    @keyframes ambientShift {
        0% { background-position: 0% 0%; }
        100% { background-position: 100% 100%; }
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    h1 {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 3.1rem !important;
        font-weight: 800 !important;
        letter-spacing: 0.06em;
        line-height: 1.08;
        color: transparent;
        background: linear-gradient(90deg, #ffffff 0%, #dbeafe 28%, #c4b5fd 60%, #67e8f9 100%);
        -webkit-background-clip: text;
        background-clip: text;
        text-shadow: 0 0 30px rgba(103, 232, 249, 0.24), 0 0 50px rgba(167, 139, 250, 0.18);
        margin-bottom: 0.45rem;
    }

    .subtitle {
        font-family: 'Manrope', sans-serif;
        font-size: 1.05rem;
        line-height: 1.7;
        color: rgba(226, 232, 240, 0.93);
        max-width: 760px;
        margin-bottom: 1.25rem;
        letter-spacing: 0.01em;
    }

    h3, h4, p, div, label, .stMetric, .stProgress {
        font-family: 'Manrope', sans-serif;
    }

    [data-testid="stFileUploader"] {
        border: 1px solid rgba(103, 232, 249, 0.35);
        border-radius: 22px;
        padding: 0.95rem;
        background: linear-gradient(135deg, rgba(255,255,255,0.08), rgba(255,255,255,0.04));
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }

    [data-testid="stImage"] img {
        border-radius: 20px;
        box-shadow: 0 14px 36px rgba(0, 0, 0, 0.32);
        border: 1px solid rgba(255, 255, 255, 0.14);
    }

    .stAlert, .stSuccess, .stError, .stInfo {
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
        border: 1px solid rgba(255,255,255,0.08);
    }

    .stProgress > div > div {
        background: linear-gradient(90deg, #67e8f9, #818cf8, #c084fc);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("MNIST Handwritten Digit Classifier")
st.markdown("<p style='font-size: 1.05rem; color: #e2e8f0; margin-top: -0.2rem; margin-bottom: 1rem;'>Upload a clear image of a handwritten digit</p>", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"],
    help="Try a grayscale image with a single centered digit.",
)

if uploaded_file is not None:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        image = Image.open(uploaded_file).convert("L")
        st.markdown("### Source Image")
        st.image(image, caption="Uploaded image", use_container_width=True)

    with col2:
        st.markdown("### Prediction Result")
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "image/jpeg")}

        with st.spinner("Analyzing the image..."):
            try:
                response = requests.post(API_URL, files=files, timeout=120)
                response.raise_for_status()
                result = response.json()

                if "error" in result:
                    st.error(result["error"])
                else:
                    st.markdown(
                        f"""
                        <div style="background:linear-gradient(135deg, rgba(103,232,249,0.18), rgba(129,140,248,0.26)); padding:18px; border-radius:20px; border:1px solid rgba(167,139,250,0.4); box-shadow: 0 12px 30px rgba(0,0,0,0.24); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);">
                            <h3 style="margin:0; color:#f8fafc; font-family:'Plus Jakarta Sans', sans-serif; font-weight:700; letter-spacing:0.02em;">Predicted Digit: {result['prediction']}</h3>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
                    st.progress(min(result["confidence"], 1.0))
                    st.caption("The model predicts the digit with the highest probability from the ANN output layer.")
            except requests.exceptions.RequestException as exc:
                st.error(f"API request failed: {exc}")
else:
    st.info("Upload an image to see the prediction results here.")
