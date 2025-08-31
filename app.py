import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
from PIL import Image

# Load the trained model
model = load_model('dog_vs_cat_model.h5')

st.title("🐶 Dog vs. Cat Classifier 🐱")
st.write("Upload an image, and I will predict if it's a dog or a cat.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")  # Ensure 3 channels
    st.image(img, caption='Uploaded Image', use_column_width=True)

    img = img.resize((128, 128))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)[0][0]
    st.write(f"🔍 Raw prediction (between 0 and 1): **{prediction:.4f}**")

    # Prediction logic
    result = "Dog 🐶" if prediction >= 0.5 else "Cat 🐱"
    st.write(f"✅ Prediction: **{result}**")
