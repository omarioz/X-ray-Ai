"""
Model architecture for wrist X-ray classification
"""
import torch
import torch.nn as nn
import torchvision.models as models
from config import MODEL_NAME, NUM_CLASSES, PRETRAINED


def get_model(model_name=MODEL_NAME, num_classes=NUM_CLASSES, pretrained=PRETRAINED):
    """
    Get the specified model architecture
    
    Args:
        model_name: Name of the model ('resnet50', 'densenet121', 'efficientnet_b0')
        num_classes: Number of output classes (2 for binary classification)
        pretrained: Whether to use pretrained weights
    
    Returns:
        model: PyTorch model
    """
    if model_name == "resnet50":
        model = models.resnet50(pretrained=pretrained)
        # Replace the final fully connected layer
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, num_classes)
        )
    
    elif model_name == "densenet121":
        model = models.densenet121(pretrained=pretrained)
        # Replace the classifier
        num_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, num_classes)
        )
    
    elif model_name == "efficientnet_b0":
        try:
            from torchvision.models import efficientnet_b0
            model = efficientnet_b0(pretrained=pretrained)
            # Replace the classifier
            num_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, num_classes)
            )
        except ImportError:
            print("EfficientNet not available in this torchvision version. Using ResNet50 instead.")
            model = models.resnet50(pretrained=pretrained)
            num_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, num_classes)
            )
    
    else:
        raise ValueError(f"Unknown model name: {model_name}. Choose from 'resnet50', 'densenet121', 'efficientnet_b0'")
    
    return model


if __name__ == "__main__":
    # Test model creation
    model = get_model()
    print(f"Model: {MODEL_NAME}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

