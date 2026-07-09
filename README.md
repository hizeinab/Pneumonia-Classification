# Pneumonia Classification from Chest X-Rays with PyTorch Lightning

A binary image classifier that predicts whether a chest X-ray shows signs of pneumonia (lung opacities), built with PyTorch Lightning and a ResNet18 backbone adapted for grayscale medical images. Includes Class Activation Maps (CAM) for visual interpretability of model predictions.

> **Note:** I'm new to the field of medical imaging. Details and comments throughout this notebook reflect that learning process, and are included to make the pipeline easier to follow for others starting out too.

#### Overview

This project trains a model on the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) dataset to classify chest X-rays as either showing signs of pneumonia or not. The pipeline covers:

- Preprocessing raw DICOM images into a resized, normalized, disk-efficient format
- A stratified train/validation split
- Training a ResNet18-based binary classifier with PyTorch Lightning
- Handling class imbalance via a weighted loss function
- Evaluating the model with standard binary classification metrics
- Visualizing *what the model is looking at* using Class Activation Maps (CAM)

#### Dataset

- **Source:** [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) (Kaggle)
- **Input:** Chest X-ray images in DICOM format (`.dcm`), originally 1024×1024, single-channel (grayscale)
- **Task:** Binary classification — pneumonia present (`Target = 1`) vs. not present (`Target = 0`)
- **Class balance:** The dataset is imbalanced (fewer positive pneumonia cases than negative), which is addressed during training (see [Handling Class Imbalance](#handling-class-imbalance) below)

#### Preprocessing

Raw DICOM images are converted into a format better suited for training a deep learning model:

1. **Load** each DICOM file and extract its pixel array.
2. **Standardize** intensity values from 8-bit encoding (0–255) down to a 0–1 range.
3. **Resize** from 1024×1024 down to 224×224 — the original resolution is unnecessarily large for the models used here and would substantially increase training time and memory usage.
4. **Cast to `float16`** before saving, to reduce disk space usage.
5. **Split** into train/validation sets using a *shuffled, stratified* split (via `sklearn.model_selection.train_test_split`) rather than a fixed positional threshold, to ensure the class balance is consistent across both sets and the split isn't dependent on the original row ordering.
6. **Save** each processed image as a `.npy` file, organized into `train/`/`val/` folders by class label.
7. **Compute dataset statistics** (mean and standard deviation of pixel intensities) from the *training set only*, for use in normalization during model input preprocessing.

#### Model Architecture

The classifier is built on **ResNet18** (via `torchvision.models`), with two modifications to adapt it for this task:

- **Input layer:** The first convolutional layer is changed to accept 1 input channel instead of 3, since chest X-rays are grayscale rather than RGB.
- **Output layer:** The final fully connected layer is changed to output a single logit instead of 1000 class scores, since this is binary classification (pneumonia vs. no pneumonia) rather than multi-class classification.

Training is implemented as a `pl.LightningModule`, with:
- `BCEWithLogitsLoss` as the loss function
- `Adam` as the optimizer
- `torchmetrics.Accuracy` for tracking training/validation accuracy across steps and epochs

#### Handling Class Imbalance

Since positive pneumonia cases are less common than negative cases in this dataset, the loss function uses a `pos_weight` term to make the model penalize missed positive cases more heavily, preventing it from simply learning to predict "no pneumonia" most of the time. This value is computed from the training set as:

```
pos_weight = num_negative_samples / num_positive_samples
```

#### Training

Training is orchestrated with PyTorch Lightning's `Trainer`, which handles:
- The training/validation loop
- GPU acceleration
- Logging metrics (loss, accuracy) via TensorBoard, for visualizing training curves
- Checkpointing the best-performing model(s) based on validation accuracy

#### Evaluation

The trained model is evaluated on the held-out validation set using standard binary classification metrics:

- **Accuracy**
- **Precision**
- **Recall**
- **Confusion Matrix**

Given the clinical nature of this task, precision and recall are tracked separately (rather than relying on accuracy alone), since accuracy alone can be misleading on imbalanced medical data — missing an actual pneumonia case (a false negative) is generally more costly than a false alarm (a false positive).

#### Interpretability: Class Activation Maps (CAM)

To understand *what regions of an X-ray the model is basing its predictions on*, this project implements [Class Activation Maps (CAM)](https://arxiv.org/abs/1512.04150) from scratch. CAM produces a heatmap over the input image, highlighting which regions most strongly influenced the model's prediction — this is especially useful in a medical context, to visually sanity-check that the model is focusing on actual lung regions rather than spurious artifacts (e.g. text labels, image borders, or other non-clinical features).

The CAM implementation:
1. Extracts the final convolutional feature map (before pooling) from the ResNet18 backbone.
2. Combines these feature maps using the trained weights of the final classification layer to produce a coarse importance map.
3. Upsamples this map back to the original image resolution and overlays it on the input X-ray for visualization.

#### Requirements

- Python 3.x
- PyTorch
- PyTorch Lightning
- torchvision
- torchmetrics
- pydicom
- opencv-python (`cv2`)
- scikit-learn
- numpy
- matplotlib
- tqdm

#### Project Structure

```
├── notebook.ipynb          # Main notebook: preprocessing, training, evaluation, CAM
├── checkpoints/             # Saved model checkpoints (.ckpt)
└── README.md
```

#### Acknowledgements

- Dataset: [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge)
- CAM method: [Learning Deep Features for Discriminative Localization](https://arxiv.org/abs/1512.04150) (Zhou et al., 2015)
- Udemy Course: Deep Learning with PyTorch for Medical Image Analysis
