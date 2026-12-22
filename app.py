import io, json, zipfile
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
st.set_page_config(page_title="Penn-Fudan U-Net", page_icon="🚶", layout="wide")
st.caption("LAB 04  /  SEMANTIC SEGMENTATION")
st.title("Penn-Fudan pedestrian segmentation")
st.write("Explore a U-Net model that separates pedestrian pixels from the background.")
metrics = json.loads(Path("artifacts/metrics.json").read_text())
m1, m2, m3, m4 = st.columns(4)
m1.metric("Held-out mean Dice", f"{metrics['dice_mean_per_image']:.3f}", border=True)
m2.metric("Held-out mean IoU", f"{metrics['iou_mean_per_image']:.3f}", border=True)
m3.metric("Input resolution", "128 × 128", border=True)
m4.metric("Global pixel accuracy", f"{metrics['pixel_accuracy']:.3f}", border=True)
st.caption(f"Test set: {metrics['n_test']} images • Dice and IoU are averaged per image • Accuracy is global • Threshold: 0.5")
archive = zipfile.ZipFile("artifacts/samples.zip")
sample_images = [Image.open(io.BytesIO(archive.read(f"image_{i}.png"))).convert("RGB") for i in range(1, 6)]
sample_truth = [Image.open(io.BytesIO(archive.read(f"truth_{i}.png"))).copy() for i in range(1, 6)]
sample_pred = [Image.open(io.BytesIO(archive.read(f"prediction_{i}.png"))).copy() for i in range(1, 6)]
metadata = json.loads(archive.read("metadata.json"))
archive.close()
@st.cache_resource
def load_model():
  import tempfile
  with tempfile.TemporaryDirectory() as tmp:
    model_path = Path(tmp) / "unet.keras"
    model_path.write_bytes(Path("artifacts/unet.part1").read_bytes() + Path("artifacts/unet.part2").read_bytes())
    return tf.keras.models.load_model(model_path, compile=False)
examples, upload_page, evaluation, training = st.tabs(["Test samples", "Upload image", "Evaluation", "Training & method"])
examples.subheader("Explore a held-out sample")
examples.caption("White = pedestrian • Black = background • All comparison panels are at model resolution.")
i = examples.selectbox("Choose a test sample", range(5), format_func=lambda j: f"Sample {j + 1} · {metadata[j]['name']}")
image = sample_images[i].resize((128, 128), Image.Resampling.BILINEAR)
gt = np.asarray(sample_truth[i]) > 0
pred = np.asarray(sample_pred[i]) > 0
overlay = np.asarray(image).copy()
overlay[pred] = (0.5 * overlay[pred] + 0.5 * np.array([245, 81, 72])).astype(np.uint8)
c1, c2, c3 = examples.columns(3)
c1.metric("Image Dice", f"{metadata[i]['dice']:.3f}", border=True)
c2.metric("Image IoU", f"{metadata[i]['iou']:.3f}", border=True)
c3.metric("Predicted foreground", f"{100 * pred.mean():.1f}%", border=True)
v1, v2, v3, v4 = examples.columns(4)
v1.image(image, caption="Input · 128 × 128", width="stretch")
v2.image(sample_truth[i], caption="Ground truth", width="stretch")
v3.image(sample_pred[i], caption="Prediction", width="stretch")
v4.image(overlay, caption="Prediction overlay", width="stretch")
missed = int(np.logical_and(gt, ~pred).sum())
extra = int(np.logical_and(~gt, pred).sum())
examples.info(f"Compared with ground truth: {missed:,} missed foreground pixels and {extra:,} extra foreground pixels. These are pixel counts, not counts of pedestrians. Inspect gaps, extra blobs and boundaries in the panels.")
upload_page.subheader("Try your own image")
upload_page.caption("PNG or JPEG • The model resizes the image to 128 × 128 before prediction.")
upload = upload_page.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
def read_upload(file):
  try: return Image.open(file).convert("RGB")
  except (OSError, ValueError): return None
uploaded_image = read_upload(upload) if upload is not None else None
if upload is not None and uploaded_image is None: upload_page.error("The image could not be read.")
if uploaded_image is None: upload_page.info("Choose an image to run inference.")
if uploaded_image is not None:
  x = np.asarray(uploaded_image.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
  probability = load_model().predict(x[None, ...], verbose=0)[0, :, :, 0]
  mask128 = probability >= 0.5
  mask = Image.fromarray(mask128.astype(np.uint8) * 255).resize(uploaded_image.size, Image.Resampling.NEAREST)
  upload_overlay = np.asarray(uploaded_image).copy()
  selected = np.asarray(mask) > 0
  upload_overlay[selected] = (0.5 * upload_overlay[selected] + 0.5 * np.array([245, 81, 72])).astype(np.uint8)
  upload_page.metric("Predicted foreground at 128 × 128", f"{100 * mask128.mean():.1f}%", border=True)
  u1, u2, u3 = upload_page.columns(3)
  u1.image(uploaded_image, caption="Input", width="stretch")
  u2.image(mask, caption="Predicted mask", width="stretch")
  u3.image(upload_overlay, caption="Prediction overlay", width="stretch")
  upload_page.caption("Mask and overlay are enlarged to the original size. No ground truth was supplied, so Dice and IoU are not available.")
evaluation.subheader("Held-out evaluation")
evaluation.write("Dice = 2TP / (2TP + FP + FN); IoU = TP / (TP + FP + FN). Both are computed for each test image and averaged. Pixel accuracy counts correctly classified pixels across the entire test set and can be high when background dominates.")
evaluation.caption(f"Selected checkpoint: {metrics.get('selected_variant', 'U-Net')} • Best validation-loss epoch: {metrics['best_epoch']} • Binary threshold: 0.5")
box = evaluation.expander("View all five test comparisons")
box.caption("Each row shows the input, ground truth and prediction at 128 × 128. White indicates pedestrian.")
for j in range(5):
  box.markdown(f"#### Sample {j + 1} · {metadata[j]['name']}")
  a, b, c = box.columns(3)
  a.image(sample_images[j].resize((128, 128), Image.Resampling.BILINEAR), caption="Input", width="stretch")
  b.image(sample_truth[j], caption="Ground truth", width="stretch")
  c.image(sample_pred[j], caption="Prediction", width="stretch")
  g = np.asarray(sample_truth[j]) > 0
  p = np.asarray(sample_pred[j]) > 0
  fn = int(np.logical_and(g, ~p).sum())
  fp = int(np.logical_and(~g, p).sum())
  box.caption(f"Dice {metadata[j]['dice']:.3f} · IoU {metadata[j]['iou']:.3f} · Missed foreground pixels {fn:,} · Extra foreground pixels {fp:,}")
evaluation.write("The comparisons reveal where foreground was missed or added; inspect pedestrian limbs, isolated false positives and boundary alignment. These pixel counts do not identify individual people.")
training.subheader("Data and training")
training.write(f"Penn-Fudan contains 170 paired images and masks. Image-level split with seed 42: {metrics['n_train']} training, {metrics['n_validation']} validation and {metrics['n_test']} test images. The test images are not used for training or checkpoint selection.")
training.write("RGB images are resized with bilinear interpolation and normalized to [0, 1]. Instance IDs greater than zero become foreground; masks use nearest-neighbor resizing. This is binary semantic segmentation, not instance separation.")
training.write(f"Selected model: {metrics.get('selected_variant', 'U-Net')}. A baseline and a wider U-Net with paired horizontal flips were compared by validation binary cross-entropy; Adam 0.001 and batch size 8 were used. The best validation-loss checkpoint was selected.")
training.image("artifacts/loss.png", caption="Training and validation binary cross-entropy · selected run", width="stretch")
training.image("artifacts/training_examples.png", caption="Five training images and binary masks before training", width="stretch")
training.markdown("**Limitations:** The dataset is small and comes from limited scenes; 128 × 128 resizing loses fine boundaries and binary masks do not separate adjacent people. Pixel accuracy can be inflated by background.")
training.markdown("**Next step:** Evaluate additional augmentation or higher-resolution inputs on an independent dataset; use validation data for model selection and keep the test set separate.")
training.markdown("[Penn-Fudan dataset · University of Pennsylvania](https://www.cis.upenn.edu/~jshi/ped_html/)")
training.caption("The baseline was previously evaluated on this same test set before this refinement. A fresh independent test is needed for an unbiased estimate.")
