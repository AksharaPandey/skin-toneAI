import streamlit as st
import cv2
import numpy as np
# --- IMPORTANT: These link your 3 files together ---
from skin_engine import analyze_skin
from utils import get_skincare_recommendations

st.title("Your Skin Assistant 🌿")
st.write("Let's analyze your skin tone and get a routine!")

# Identify user via camera input

img_file_buffer = st.camera_input("Take a picture to begin")

if img_file_buffer is not None:
    # --- Step 1: Process the Image ---
    bytes_data = img_file_buffer.getvalue()
    img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

    # --- Step 2: Use your Skin Engine (MediaPipe) ---
    # This replaces the 'np.random.choice' logic
    avg_color, detected_tone = analyze_skin(img)

    if avg_color is not None:
        st.image(img, caption='Captured Image.', use_container_width=True)
        st.success(f"Analysis Complete! Tone: {detected_tone}")
        
        # --- Step 3: Use your Utils (Gemini) ---
        # This replaces the 'recommendations' dictionary
        with st.spinner("Consulting Gemini AI for your personalized routine..."):
            advice = get_skincare_recommendations(detected_tone, avg_color)
            st.markdown("### 📋 Your AI-Generated Routine")
            st.write(advice)
    else:
        st.error("Face not detected. Please ensure your forehead is visible and try again.")