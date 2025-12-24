"""
Data augmentation and preprocessing transforms
"""
import torchvision.transforms as transforms
from config import IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD, USE_AUGMENTATION, ROTATION_DEGREES, HORIZONTAL_FLIP_PROB


def get_train_transforms():
    """Get training data augmentation pipeline"""
    if USE_AUGMENTATION:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomRotation(ROTATION_DEGREES),
            transforms.RandomHorizontalFlip(p=HORIZONTAL_FLIP_PROB),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
        ])


def get_val_transforms():
    """Get validation data preprocessing pipeline (no augmentation)"""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
    ])



