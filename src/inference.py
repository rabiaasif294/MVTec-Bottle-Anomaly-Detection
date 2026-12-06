
import torch
import torch.nn.functional as F
from torchvision import transforms

from config import (
    DEVICE,
    IMAGE_SIZE,
    CNN_THRESHOLD,
    RESNET_THRESHOLD,
    CNN_PIXEL_THRESHOLD,
    RESNET_PIXEL_THRESHOLD,
    RESNET_MEAN,
    RESNET_STD
)

from .load_models import load_models


# Load trained models
cnn_model, resnet_model, memory_bank = load_models()


# Image transformation
image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


# ResNet normalization
resnet_mean = torch.tensor(
    RESNET_MEAN, device=DEVICE
).view(1, 3, 1, 1)

resnet_std = torch.tensor(
    RESNET_STD, device=DEVICE
).view(1, 3, 1, 1)


def predict_image(image):

    image = image.convert("RGB")
    tensor = image_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        # CNN Autoencoder
        reconstructed = cnn_model(tensor)

        cnn_map = torch.abs(
            tensor - reconstructed
        ).mean(dim=1, keepdim=True)

        cnn_score = cnn_map.mean().item()

        # ResNet18 Feature Extraction
        normalized = (tensor - resnet_mean) / resnet_std

        features = resnet_model(normalized)

        features = F.adaptive_avg_pool2d(
            features, (16, 16)
        )

        features = features.permute(0, 2, 3, 1)
        features = features.reshape(-1, 128)

        # Calculate nearest-neighbour distances in chunks
        distances = []

        for start in range(0, len(features), 512):

            feature_chunk = features[start:start + 512]

            distance = torch.cdist(
                feature_chunk,
                memory_bank
            )

            distances.append(distance.min(dim=1).values)

        distances = torch.cat(distances)

        resnet_map = distances.reshape(1, 1, 16, 16)

        resnet_map = F.interpolate(
            resnet_map,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        resnet_score = resnet_map.max().item()

    return {
        "cnn_score": cnn_score,
        "cnn_prediction": (
            "Defective" if cnn_score > CNN_THRESHOLD else "Normal"
        ),
        "cnn_anomaly_map": cnn_map.squeeze().cpu().numpy(),

        "resnet_score": resnet_score,
        "resnet_prediction": (
            "Defective" if resnet_score > RESNET_THRESHOLD else "Normal"
        ),
        "resnet_anomaly_map": resnet_map.squeeze().cpu().numpy(),

        "cnn_pixel_threshold": CNN_PIXEL_THRESHOLD,
        "resnet_pixel_threshold": RESNET_PIXEL_THRESHOLD
    }
