# Project Notes

## Dataset Preparation

- Dataset: MVTec Anomaly Detection
- Selected category: Bottle
- Training data contains only normal images.
- Training/validation split: 80% / 20%.
- Random seed: 42.
- Image size: 256 × 256.
- Test set: 83 images (20 normal and 63 defective).

## CNN Autoencoder

- Architecture: Custom convolutional encoder-decoder.
- Training: 15 epochs.
- Optimizer: Adam.
- Learning rate: 0.001.
- Loss function: Mean Squared Error (MSE).
- Anomaly score: Mean pixel-wise reconstruction error.

## ResNet18

- Architecture: Pretrained ResNet18.
- Feature extraction: Through layer2.
- Trainable parameters: None.
- Anomaly detection: Nearest-neighbor feature distance.
- Memory bank: 10,000 sampled feature vectors.
- Feature maps are resized to 256 × 256 for localization.

## Threshold Selection

Thresholds were selected using normal validation data rather than defective test samples.

- Image-level threshold: 95th percentile of normal validation image scores.
- Pixel-level threshold: 99th percentile of normal validation pixel scores.

This approach helps identify unusual images and pixels while limiting false alarms on normal products.

## Industrial Considerations

In factory inspection, a false negative means a defective product is incorrectly accepted. This can be more costly because the defect may reach customers.

A false positive means a normal product is flagged as defective. This increases inspection time and production costs.

Therefore, threshold selection should consider the cost of missed defects while also controlling unnecessary false alarms.

## Observations

- CNN Autoencoder showed weak image-level anomaly separation.
- ResNet18 achieved substantially higher image-level and pixel-level AUROC.
- ResNet18 localized most defective regions, although some predicted boundaries were not precise.
- The ResNet18 image-level evaluation missed three defective test images at the selected threshold.
- CNN Autoencoder missed 30 defective test images and produced 12 false alarms.

## Current Status

- [x] CNN Autoencoder
- [x] ResNet18 feature-based anomaly detection
- [x] Image-level evaluation
- [x] Pixel-level evaluation
- [x] Threshold selection
- [x] Failure inspection
- [ ] Dockerization
