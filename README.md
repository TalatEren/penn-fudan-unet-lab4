# Lab 4: U-Net on Penn-Fudan

Binary pedestrian semantic segmentation using the [Penn-Fudan dataset](https://www.cis.upenn.edu/~jshi/ped_html/).

## Data and method

All 170 image-mask pairs were matched by filename. Nonzero instance IDs were converted to foreground 1; background remains 0. RGB images were resized to 128 x 128 using bilinear interpolation and normalized to [0, 1]; masks used nearest-neighbor interpolation.

An image-level split with seed 42 produced 118 training, 26 validation and 26 test images. The test set was not used for training or checkpoint selection.

The Keras U-Net has four encoder levels, skip connections, a transposed-convolution decoder and a sigmoid output. Adam learning rate 0.001, binary cross-entropy, batch size 8 and 25 epochs were used. The checkpoint with lowest validation loss was selected.

## Held-out test results

- Mean Dice per image: 0.6178

- Mean IoU per image: 0.4620

- Global pixel accuracy: 0.8952; threshold: 0.5; best epoch: 24

Dice = 2TP/(2TP+FP+FN) and IoU = TP/(TP+FP+FN), computed per image and averaged. Accuracy is the proportion of correctly classified pixels over the full test set. A small epsilon is used to handle empty masks.

![Training and validation loss](artifacts/loss.png)

![Training images and ground truth before training](artifacts/training_examples.png)

![Five test images, ground truth and predictions](artifacts/test_examples.png)

## Interpretation and limitations

Loss generally decreased over training, with minimum validation loss at epoch 24. The test examples show detected pedestrians as well as missed or imperfect regions; overlap scores should be considered alongside pixel accuracy, which can be inflated by background pixels.

The dataset is small and comes from limited scenes, so performance on new settings is uncertain. Resizing to 128 x 128 can lose small pedestrians and boundary detail. Binary segmentation merges adjacent people rather than distinguishing instances.

A possible improvement is synchronized image-mask augmentation and higher-resolution inputs; select changes using validation data and evaluate again on an independent test set.

## Run

The Colab notebook reproduces training, evaluation and visualizations. For the app, install dependencies with `pip install -r requirements.txt` and run `streamlit run app.py`. For Streamlit Community Cloud, select this repository, its branch and `app.py` as the entry point.

`artifacts/unet.keras` is the validation-selected model. The JSON metrics and history and the PNG figures are outputs from this run. Dataset source: University of Pennsylvania, Penn-Fudan Database for Pedestrian Detection and Segmentation.

The deployed app includes five selectable held-out test images with their binary ground truth, predictions, per-image Dice and IoU, and qualitative observations. You can also upload a PNG or JPEG.