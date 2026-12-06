from pathlib import Path
import torch


# Project directories
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Model file paths
CNN_MODEL_PATH = MODEL_DIR / "cnn_autoencoder.pth"
RESNET_MODEL_PATH = MODEL_DIR / "resnet18.pth"
MEMORY_BANK_PATH = MODEL_DIR / "resnet_memory_bank.pth"

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image configuration
IMAGE_SIZE = 256

# Image-level anomaly thresholds
CNN_THRESHOLD = 0.025114058
RESNET_THRESHOLD = 2.0628846

# Pixel-level anomaly thresholds
CNN_PIXEL_THRESHOLD = 0.1039845869
RESNET_PIXEL_THRESHOLD = 1.1827558279

# ResNet normalization values
RESNET_MEAN = (0.485, 0.456, 0.406)
RESNET_STD = (0.229, 0.224, 0.225)