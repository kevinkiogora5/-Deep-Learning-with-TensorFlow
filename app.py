# ----------------------------------------------------------
# ✨ MNIST HANDWRITTEN DIGIT RECOGNITION APP
# Built with Streamlit and TensorFlow (CNN)
# ----------------------------------------------------------

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps

# ----------------------------------------------------------
# 1️⃣ Load the trained CNN model
# ----------------------------------------------------------
MODEL_PATH = "mnist_cnn_model.h5"
model = load_model(MODEL_PATH)

# ----------------------------------------------------------
# 2️⃣ Page title & description
# ----------------------------------------------------------
st.title("🖊️ Handwritten Digit Recognition")
st.write("""
This app uses a **Convolutional Neural Network (CNN)** trained on the MNIST dataset  
to recognize handwritten digits (0–9).  
Upload an image of a digit (28x28 grayscale), or draw one below.
""")

# ----------------------------------------------------------
# 3️⃣ File uploader
# ----------------------------------------------------------
uploaded_file = st.file_uploader("📤 Upload an image of a handwritten digit (PNG/JPG):", type=["png", "jpg", "jpeg"])

# ----------------------------------------------------------
# 4️⃣ Helper: Preprocess image for the CNN
# ----------------------------------------------------------
def preprocess_image(image):
    # Convert to grayscale
    image = image.convert("L")

    # Resize to 28x28 (MNIST standard)
    image = ImageOps.fit(image, (28, 28), Image.Resampling.LANCZOS)

    # Convert to numpy array and normalize
    img_array = np.array(image)
    img_array = 255 - img_array  # Invert colors (white background, black digit)
    img_array = img_array / 255.0

    # Reshape for model input
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array

# ----------------------------------------------------------
# 5️⃣ Process uploaded image and predict
# ----------------------------------------------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="🖼️ Uploaded Image", use_container_width=True)

    # Preprocess
    processed_image = preprocess_image(image)

    # Predict
    prediction = model.predict(processed_image)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    # Display results
    st.subheader("🔍 Prediction Result")
    st.write(f"**Predicted Digit:** {predicted_class}")
    st.write(f"**Model Confidence:** {confidence:.2f}%")

    st.markdown("---")
    st.caption("👨‍💻 Developed by Kevo Waria | AI Tools Assignment")
else:
    st.info("Please upload an image to start digit recognition.")
