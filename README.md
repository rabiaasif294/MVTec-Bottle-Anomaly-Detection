# MVTec Bottle Anomaly Detection

Anomaly detection on the **bottle** category of the MVTec Anomaly Detection (AD) dataset using two approaches: a custom CNN Autoencoder and pretrained ResNet18.

## Project Overview

This project identifies defective bottle images and localizes defects using anomaly maps.

### Models

1. **CNN Autoencoder**
   - Trained on normal bottle images only.
   - Uses reconstruction error to identify anomalies.

2. **ResNet18**
   - Uses pretrained ResNet18 as a feature extractor.
   - Uses nearest-neighbor feature distances to detect anomalies.

## Dataset

- Dataset: MVTec AD
- Category: Bottle
- Training images: 209 normal images
- Validation images: 42 normal images
- Test images: 83 images (20 normal, 63 defective)

## Results

| Metric | CNN Autoencoder | ResNet18 |
|---|---:|---:|
| Image AUROC | 50.63% | 99.84% |
| Image Accuracy | 49.40% | 96.39% |
| Image Precision | 73.33% | 100.00% |
| Image Recall | 52.38% | 95.24% |
| Image F1 | 61.11% | 97.56% |
| Pixel AUROC | 60.30% | 98.23% |
| Pixel Accuracy | 93.52% | 93.24% |
| Pixel Precision | 24.26% | 45.87% |
| Pixel Recall | 5.74% | 94.66% |
| Pixel F1 | 9.28% | 61.80% |

## Conclusion

ResNet18 performed considerably better than the custom CNN Autoencoder for both image-level anomaly detection and pixel-level defect localization.

## Tools and Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Kaggle

## Project Status

- [x] Dataset preparation
- [x] CNN Autoencoder implementation
- [x] ResNet18 feature extraction
- [x] Image-level evaluation
- [x] Pixel-level evaluation
- [ ] Dockerization

## License

The MVTec AD dataset is provided under the CC BY-NC-SA 4.0 license. Refer to the dataset's license terms before using or redistributing it.
