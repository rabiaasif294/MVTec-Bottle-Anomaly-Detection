
import torch
import torch.nn.functional as F
from torchvision import transforms

from .load_models import load_models, DEVICE

IMAGE_SIZE = 256

CNN_THRESHOLD = 0.025114058
RESNET_THRESHOLD = 2.0628846

CNN_PIXEL_THRESHOLD = 0.1039845869
RESNET_PIXEL_THRESHOLD = 1.1827558279

cnn_model, resnet_model, memory_bank = load_models()

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

resnet_mean = torch.tensor(
    [0.485, 0.456, 0.406], device=DEVICE
).view(1, 3, 1, 1)

resnet_std = torch.tensor(
    [0.229, 0.224, 0.225], device=DEVICE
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
