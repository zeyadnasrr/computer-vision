import cv2
import numpy as np
import streamlit as st
from PIL import Image

st.title("Camera X-Ray: ISP & Lens Distortion Visualizer")
uploaded = st.file_uploader("Upload a photo", type=["png", "jpg", "jpeg"])
k1 = st.slider("Radial Distortion k1", -0.5, 0.5, -0.15, 0.01)
gamma = st.slider("Display Gamma", 0.5, 3.0, 2.2, 0.1)

if uploaded:
    img = cv2.cvtColor(np.array(Image.open(uploaded).convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    K = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float32)
    dist = np.array([k1, 0, 0, 0], dtype=np.float32)
    undist = cv2.undistort(img, K, dist)
    lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]).astype("uint8")
    out = cv2.LUT(undist, lut)
    st.image([cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cv2.cvtColor(out, cv2.COLOR_BGR2RGB)],
             caption=["Original", "Undistorted + Gamma Adjusted"], width=320)
