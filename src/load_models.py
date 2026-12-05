
import torch
from torchvision import models
from .models import CNNAutoencoder

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models():
    # Load CNN Autoencoder
    cnn_model = CNNAutoencoder().to(DEVICE)

    cnn_model.load_state_dict(
        torch.load(
            "models/cnn_autoencoder.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )
    cnn_model.eval()

    # Load complete pretrained ResNet18 checkpoint
    resnet_model = models.resnet18(weights=None)

    resnet_model.load_state_dict(
        torch.load(
            "models/resnet18.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    # Extract features up to layer2
    resnet_feature_extractor = torch.nn.Sequential(
        resnet_model.conv1,
        resnet_model.bn1,
        resnet_model.relu,
        resnet_model.maxpool,
        resnet_model.layer1,
        resnet_model.layer2
    ).to(DEVICE)

    resnet_feature_extractor.eval()

    for param in resnet_feature_extractor.parameters():
        param.requires_grad = False

    # Load ResNet memory bank
    memory_bank = torch.load(
        "models/resnet_memory_bank.pth",
        map_location=DEVICE,
        weights_only=True
    )

    print("Both models loaded successfully!")
    print("Memory bank shape:", memory_bank.shape)
    print("Device:", DEVICE)

    return cnn_model, resnet_feature_extractor, memory_bank
