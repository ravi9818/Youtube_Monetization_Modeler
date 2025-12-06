import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

MODEL_PATH = Path("outputs/final_model.pkl")

st.title("YouTube Monetization Modeler")

st.write("Enter YouTube video metrics below:")

model = joblib.load(MODEL_PATH)

views = st.number_input("Views", value=10000)
likes = st.number_input("Likes", value=500)
comments = st.number_input("Comments", value=50)
watch_time = st.number_input("Watch Time (minutes)", value=300)
video_length = st.number_input("Video Length (minutes)", value=5)
subscribers = st.number_input("Subscribers", value=10000)
category = st.text_input("Category", "Education")
device = st.text_input("Device", "Mobile")

df = pd.DataFrame([{
    "views": views,
    "likes": likes,
    "comments": comments,
    "watch_time_minutes": watch_time,
    "video_length_minutes": video_length,
    "subscribers": subscribers,
    "category": category,
    "device": device,
    "days_since_upload": 10,
    "engagement": (likes + comments) / max(views, 1),
    "likes_per_view": likes / max(views, 1),
    "view_velocity": views / 10
}])

if st.button("Predict Revenue"):
    pred_log = model.predict(df)
    pred = np.expm1(pred_log)[0]
    st.success(f"Predicted Revenue: ${pred:.2f}")
