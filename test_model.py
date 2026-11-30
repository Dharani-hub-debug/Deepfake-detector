import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_NAME = "ashish-001/deepfake-detection-using-ViT"

print("Downloading / loading the model... (first time takes a few minutes)")

# The processor converts an image into numbers the model understands
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

# The model is the trained neural network itself
model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
model.eval()  # switch to prediction mode (no training)

print("\nModel loaded successfully!")
print("Architecture:", model.config.model_type)
print("Number of output classes:", model.config.num_labels)
print("Image size expected:", processor.size)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters (weights): {total_params:,}")