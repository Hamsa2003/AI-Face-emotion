import streamlit as st
from deepface import DeepFace
import pandas as pd
from datetime import datetime
from PIL import Image
import numpy as np

st.set_page_config(page_title="AI Emotion Detector", layout="centered")

st.title("🎭 AI Face Emotion Detector (Cloud Version)")

st.write("Take a photo and detect emotion.")

# Use browser camera
image = st.camera_input("Take a picture")

if image is not None:
    img = Image.open(image)
    img_array = np.array(img)

    st.image(img, caption="Captured Image", use_column_width=True)

    try:
        analysis = DeepFace.analyze(
            img_array,
            actions=['emotion'],
            enforce_detection=False
        )

        emotions = analysis[0]['emotion']
        dominant_emotion = analysis[0]['dominant_emotion']
        confidence = emotions[dominant_emotion]

        st.success(f"Dominant Emotion: {dominant_emotion} ({confidence:.2f}%)")

        # Save to CSV
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        data = pd.DataFrame([[now, dominant_emotion, confidence]],
                            columns=["Time", "Emotion", "Confidence"])

        try:
            old_data = pd.read_csv("emotion_log.csv")
            new_data = pd.concat([old_data, data], ignore_index=True)
            new_data.to_csv("emotion_log.csv", index=False)
        except:
            data.to_csv("emotion_log.csv", index=False)

        st.bar_chart(emotions)

    except Exception as e:
        st.error("Face not detected. Try again.")