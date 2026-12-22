import io, json, zipfile
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
st.set_page_config(page_title="Penn-Fudan U-Net", layout="wide")
st.title("Penn-Fudan U-Net: Pedestrian Segmentation")
st.caption("Binary segmentation at 128 x 128 pixels, threshold 0.5. White is pedestrian; black is background.")
metrics = json.loads(Path("artifacts/metrics.json").read_text())
a, b, c = st.columns(3)
a.metric("Mean Dice per image", f"{metrics['dice_mean_per_image']:.3f}")
b.metric("Mean IoU per image", f"{metrics['iou_mean_per_image']:.3f}")
c.metric("Global pixel accuracy", f"{metrics['pixel_accuracy']:.3f}")
st.caption(f"Test images: {metrics['n_test']}; best validation-loss epoch: {metrics['best_epoch']}.")
st.subheader("Training and test results")
st.image("artifacts/loss.png", caption="Training and validation loss")
st.image("artifacts/training_examples.png", caption="Before training: images and ground-truth binary masks")
archive = zipfile.ZipFile("artifacts/samples.zip")
sample_images = [Image.open(io.BytesIO(archive.read(f"image_{i}.png"))).convert("RGB") for i in range(1, 6)]
sample_truth = [Image.open(io.BytesIO(archive.read(f"truth_{i}.png"))).copy() for i in range(1, 6)]
sample_pred = [Image.open(io.BytesIO(archive.read(f"prediction_{i}.png"))).copy() for i in range(1, 6)]
metadata = json.loads(archive.read("metadata.json"))
archive.close()
names = [item["name"] for item in metadata]
scores = [(item["dice"], item["iou"]) for item in metadata]
comments = [
    "Pedestrian regions are detected, but lower limbs and narrow gaps are missed or fragmented; contours are coarse.",
    "The main pedestrian is detected, but arms and legs are incomplete. An isolated false-positive region appears at left; the outline is thickened.",
    "The right pedestrian is largely detected, while the left one is only partly captured. A small false-positive spot appears above; boundaries are coarse.",
    "The torso is detected, but much of the arms and legs is missed. The narrow, disconnected prediction poorly follows the boundary.",
    "Several pedestrians are partly captured, with missed portions and an isolated false-positive spot. The outlines are elongated and irregular.",
]
st.subheader("Held-out test examples")
st.caption("Images are resized to 128 x 128 for comparison. Masks are binary; predictions use the saved best validation-loss checkpoint.")
st.caption("Qualitative observations describe this saved checkpoint; review them if the model is retrained.")
for i in range(5):
  st.markdown(f"#### Sample {i + 1}: {names[i]}")
  left, middle, right = st.columns(3)
  left.image(sample_images[i].resize((128, 128), Image.Resampling.BILINEAR), caption="Image", width="stretch")
  middle.image(sample_truth[i], caption="Ground truth", width="stretch")
  right.image(sample_pred[i], caption="Prediction", width="stretch")
  st.caption(f"Sample {i + 1}: Dice {scores[i][0]:.3f}; IoU {scores[i][1]:.3f}.")
  st.write(comments[i])
st.markdown("**Limitations:** The dataset is small and from limited scenes; 128 x 128 resizing loses fine boundaries. Binary masks do not separate adjacent people. **Improvement:** Try augmentation and higher-resolution inputs, then evaluate on an independent dataset.")
st.subheader("Try a test sample or your own image")
choice = st.selectbox("Choose an input", ["Upload your own"] + [f"Test sample {i}" for i in range(1, 6)])
upload = st.file_uploader("Choose a PNG or JPEG image", type=["png", "jpg", "jpeg"]) if choice == "Upload your own" else None
if choice == "Upload your own" and upload is None: st.info("Choose an image to run inference."); st.stop()
try: image = Image.open(upload).convert("RGB") if upload is not None else sample_images[int(choice[-1]) - 1]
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
left.image(image, caption="Input image", width="stretch")
middle.image(mask, caption="Predicted mask", width="stretch")
right.image(overlay, caption="Mask overlay", width="stretch")
