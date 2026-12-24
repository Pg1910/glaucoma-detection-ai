import streamlit as st
from PIL import Image
import numpy as np

from src.preprocess import preprocess_image
from src.unet_segmentation import load_unet, get_od_oc_masks, calculate_cdr
from src.eomt_infer import load_eomt, eomt_predict
from src.dino_infer import load_dino, dino_predict
from src.fusion import fuse_predictions

@st.cache_resource
def load_models():
    unet = load_unet("models/UNet_OD_OC.pth")
    eomt = load_eomt("models/EOMT_best_model.pth")
    dino = load_dino("models/DINO_Refuge2_HYGD.pth")
    return unet, eomt, dino

unet_model, eomt_model, dino_model = load_models()

st.title("GlaucFusion Glaucoma Detection AI")

uploaded = st.file_uploader("Upload Fundus Image", type=["png", "jpg", "jpeg"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Input Image", use_column_width=True)

    img_np = np.array(img)
    processed = preprocess_image(img_np)

    if processed is None:
        st.error("Image is blurry or low quality.")
        st.stop()

    od_mask, oc_mask = get_od_oc_masks(unet_model, processed)
    cdr = calculate_cdr(od_mask, oc_mask)

    eomt_prob = eomt_predict(eomt_model, processed, od_mask, oc_mask)
    dino_prob = dino_predict(dino_model, processed)

    final_prob, label = fuse_predictions(eomt_prob, dino_prob)

    st.write(f"CDR: {cdr:.2f}")
    st.write(f"EOMT Prediction: {eomt_prob:.3f}")
    st.write(f"DINOv2 Prediction: {dino_prob:.3f}")
    st.write(f"Final Probability: {final_prob:.3f}")
    st.subheader(f"Final Prediction: {label}")

    st.image(od_mask * 255, caption="Optic Disc Mask", width=256)
    st.image(oc_mask * 255, caption="Optic Cup Mask", width=256)
