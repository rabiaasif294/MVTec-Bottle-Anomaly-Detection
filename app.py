
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

from src.inference import predict_image
from config import CNN_THRESHOLD, RESNET_THRESHOLD


st.set_page_config(
    page_title="MVTec Bottle Anomaly Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("MVTec Bottle Anomaly Detection")
st.write("Compare CNN Autoencoder and ResNet18 predictions.")

uploaded_file = st.file_uploader(
    "Upload a bottle image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(image, width=350)

    with st.spinner("Analyzing image using both models..."):
        results = predict_image(image)

    st.divider()
    st.subheader("Model Predictions")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### CNN Autoencoder")
        st.metric("Prediction", results["cnn_prediction"])
        st.write("Anomaly Score:", round(results["cnn_score"], 6))
        st.write("Threshold:", CNN_THRESHOLD)

        fig, ax = plt.subplots()
        ax.imshow(results["cnn_anomaly_map"], cmap="hot")
        ax.set_title("CNN Anomaly Map")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("### ResNet18")
        st.metric("Prediction", results["resnet_prediction"])
        st.write("Anomaly Score:", round(results["resnet_score"], 6))
        st.write("Threshold:", RESNET_THRESHOLD)

        fig, ax = plt.subplots()
        ax.imshow(results["resnet_anomaly_map"], cmap="hot")
        ax.set_title("ResNet18 Anomaly Map")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

    st.info(
        "These predictions use the thresholds selected "
        "from normal validation images in the experiment."
    )
