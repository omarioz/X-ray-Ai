"""
Transforms for detection dataset
Note: YOLO (ultralytics) handles most transforms internally,
but this module provides utilities for custom transforms if needed
"""
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from typing import Tuple, Dict, Any


class DetectionTransform:
    """
    Custom transform wrapper for detection that handles both image and targets
    """
    def __init__(self, image_transform=None):
        """
        Args:
            image_transform: Transform to apply to image
        """
        self.image_transform = image_transform
    
    def __call__(self, image: Image.Image, target: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Apply transform to image and target
        
        Args:
            image: PIL Image
            target: Dictionary with 'boxes' and 'labels'
        
        Returns:
            Transformed image and target
        """
        if self.image_transform:
            image = self.image_transform(image)
        
        return image, target


def get_detection_transforms(image_size: int = 640, 
                            normalize: bool = True,
                            mean: list = [0.485, 0.456, 0.406],
                            std: list = [0.229, 0.224, 0.225]):
    """
    Get transforms for detection dataset
    
    Args:
        image_size: Target image size
        normalize: Whether to normalize
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Transform for images
    """
    transform_list = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ]
    
    if normalize:
        transform_list.append(transforms.Normalize(mean=mean, std=std))
    
    return transforms.Compose(transform_list)


def get_train_transforms(image_size: int = 640,
                        normalize: bool = True,
                        mean: list = [0.485, 0.456, 0.406],
                        std: list = [0.229, 0.224, 0.225]):
    """
    Get training transforms (YOLO handles augmentation internally,
    but this provides basic transforms if needed)
    
    Args:
        image_size: Target image size
        normalize: Whether to normalize
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Transform for training images
    """
    # YOLO handles augmentation, so we just do basic preprocessing
    return get_detection_transforms(image_size, normalize, mean, std)


def get_val_transforms(image_size: int = 640,
                      normalize: bool = True,
                      mean: list = [0.485, 0.456, 0.406],
                      std: list = [0.229, 0.224, 0.225]):
    """
    Get validation transforms (no augmentation)
    
    Args:
        image_size: Target image size
        normalize: Whether to normalize
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Transform for validation images
    """
    return get_detection_transforms(image_size, normalize, mean, std)


def update_bboxes_after_resize(bboxes: torch.Tensor,
                              old_size: Tuple[int, int],
                              new_size: Tuple[int, int]) -> torch.Tensor:
    """
    Update bounding boxes after image resize
    
    Args:
        bboxes: Bounding boxes in format [x_center, y_center, width, height] (normalized)
        old_size: (width, height) of original image
        new_size: (width, height) of resized image
    
    Returns:
        Updated bounding boxes (still normalized)
    """
    # Since bboxes are normalized, they don't need updating after resize
    # This function is here for completeness if absolute coordinates are used
    return bboxes


def update_bboxes_after_flip(bboxes: torch.Tensor, 
                             image_width: int,
                             horizontal: bool = True) -> torch.Tensor:
    """
    Update bounding boxes after horizontal/vertical flip
    
    Args:
        bboxes: Bounding boxes in format [x_center, y_center, width, height] (normalized)
        image_width: Image width (for denormalization)
        horizontal: If True, horizontal flip; else vertical flip
    
    Returns:
        Updated bounding boxes
    """
    bboxes = bboxes.clone()
    
    if horizontal:
        # Flip x_center: new_x = 1.0 - old_x
        bboxes[:, 0] = 1.0 - bboxes[:, 0]
    else:
        # Flip y_center: new_y = 1.0 - old_y
        bboxes[:, 1] = 1.0 - bboxes[:, 1]
    
    return bboxes


# Note: YOLO (ultralytics) handles most data augmentation internally including:
# - Mosaic augmentation
# - MixUp augmentation
# - Horizontal flip
# - Color jitter
# - Random affine transforms
# - And more...
# 
# These transforms are mainly for custom preprocessing if needed.
# For standard YOLO training, ultralytics handles everything automatically.

