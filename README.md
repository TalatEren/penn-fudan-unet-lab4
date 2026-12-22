# Lab 4: U-Net on Penn-Fudan

Binary pedestrian semantic segmentation with a Keras U-Net and a Streamlit demo.

## Data and preprocessing

The 170 [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/) image-mask pairs are matched by filename. RGB images are resized to 128 x 128 with bilinear interpolation and normalized to [0, 1]. Nonzero instance IDs become foreground; masks use nearest-neighbor resizing.

An image-level split with seed 42 gives 118 training, 26 validation and 26 test images.

## Training and selection

A four-level baseline U-Net (16-256 filters, 25 epochs) and a wider U-Net (32-512 filters, 30 epochs) were trained with Adam 0.001, binary cross-entropy and batch size 8. The wider candidate adds paired horizontal flips to training only. Checkpoints and the variant were selected by minimum validation loss, not by test scores.

Selected: **wider U-Net with horizontal flips**. Best epoch: 28. Minimum validation loss: baseline 0.2187; candidate 0.1567.

## Test results

- Mean Dice per image: 0.7855

- Mean IoU per image: 0.6607

- Global pixel accuracy: 0.9245; threshold 0.5

Dice = 2TP/(2TP+FP+FN) and IoU = TP/(TP+FP+FN), computed per image then averaged. Accuracy is computed across all test pixels and may be inflated by background. A small epsilon handles empty masks.

The baseline was previously evaluated on this same test set before this refinement. Although the new variant was selected by validation loss, the test set is no longer a fully fresh estimate; evaluation on an independent dataset is needed.

## Visuals

- [Training and validation loss](artifacts/loss.png)

- [Five training images and binary masks](artifacts/training_examples.png)

- [Five test images, ground truth and predictions](artifacts/test_examples.png)

The app also provides a sample selector with per-image Dice, IoU, foreground coverage and pixel error counts, plus an upload demo.

## Limitations and improvement

The dataset is small and from limited scenes. Resizing loses fine boundaries and binary segmentation cannot separate touching individuals. Predictions can miss people or limbs and include false positives. Try additional paired augmentation or higher-resolution inputs and evaluate on independent data.

## Run

The notebook reproduces training and evaluation. For the app: `pip install -r requirements.txt` then `streamlit run app.py`. The selected model and generated artifacts are required in `artifacts/`.

The checkpoint is stored losslessly as artifacts/unet.part1 and unet.part2 to fit the browser upload limit. The app joins them in a temporary file when loading.