import cv2
import numpy as np
import streamlit as st
from PIL import Image
from utils import gray_world_white_balance

st.title("Mini-ISP Interactive Pipeline")
uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
gamma = st.slider("Gamma", 0.5, 3.0, 2.2, 0.1)
use_wb = st.checkbox("Apply Gray-World White Balance", value=True)
black_level = st.slider("Black Level Offset", 0, 40, 0, 1)

if uploaded:
    img = cv2.cvtColor(np.array(Image.open(uploaded).convert("RGB")), cv2.COLOR_RGB2BGR)
    out = np.clip(img.astype(np.float32) - black_level, 0, 255).astype(np.uint8)
    if use_wb:
        out = gray_world_white_balance(out)
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    out = cv2.LUT(out, table)
    st.image([cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cv2.cvtColor(out, cv2.COLOR_BGR2RGB)],
             caption=["Original", "ISP Output"], width=320)
