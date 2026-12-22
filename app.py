import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
st.set_page_config(page_title="Penn-Fudan U-Net", layout="wide")
st.title("Penn-Fudan U-Net: Pedestrian Segmentation")
st.caption("Binary segmentation at 128 x 128 pixels, threshold 0.5. The model was trained on Penn-Fudan.")
metrics = json.loads(Path("artifacts/metrics.json").read_text())
a, b, c = st.columns(3)
a.metric("Mean Dice per image", f'{metrics["dice_mean_per_image"]:.3f}')
b.metric("Mean IoU per image", f'{metrics["iou_mean_per_image"]:.3f}')
c.metric("Global pixel accuracy", f'{metrics["pixel_accuracy"]:.3f}')
st.caption(f'Test images: {metrics["n_test"]}; best validation-loss epoch: {metrics["best_epoch"]}.')
st.subheader("Training and test results")
st.image("artifacts/loss.png", caption="Training and validation loss")
st.image("artifacts/training_examples.png", caption="Before training: images and ground-truth masks")
st.image("artifacts/test_examples.png", caption="Test: image, ground truth and prediction")
st.markdown("**Limitations:** The dataset is small and drawn from limited scenes; resizing to 128 x 128 loses fine boundaries. Binary masks do not separate adjacent people. **Improvement:** Try augmentation and higher-resolution inputs, then evaluate on an independent dataset.")
st.subheader("Try your own image")
upload = st.file_uploader("Choose a PNG or JPEG image", type=["png", "jpg", "jpeg"])
if upload is None: st.info("Upload an image to run inference."); st.stop()
try: image = Image.open(upload).convert("RGB")
except Exception: st.error("The image could not be read."); st.stop()
@st.cache_resource
def load_model(): return tf.keras.models.load_model("artifacts/unet.keras", compile=False)
x = np.asarray(image.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
probability = load_model().predict(x[None, ...], verbose=0)[0, :, :, 0]
mask = Image.fromarray((probability >= 0.5).astype(np.uint8) * 255).resize(image.size, Image.Resampling.NEAREST)
overlay = np.array(image).copy()
selected = np.asarray(mask) > 0
overlay[selected] = (0.5 * overlay[selected] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
left, middle, right = st.columns(3)
left.image(image, caption="Input image", use_container_width=True)
middle.image(mask, caption="Predicted mask", use_container_width=True)
right.image(overlay, caption="Mask overlay", use_container_width=True)
