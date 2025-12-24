"""
YOLO model for wrist fracture detection
"""
from ultralytics import YOLO
import os
from config import (
    YOLO_MODEL_SIZE, 
    YOLO_PRETRAINED, 
    YOLO_NUM_CLASSES,
    DETECTION_CHECKPOINT_DIR,
    DETECTION_BEST_MODEL_NAME,
    DETECTION_LAST_MODEL_NAME
)


def get_yolo_model(model_size=None, pretrained=None, num_classes=None):
    """
    Initialize YOLO model for fracture detection
    
    Args:
        model_size: YOLO model size (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
        pretrained: Whether to use pretrained weights
        num_classes: Number of classes (1 for fracture detection)
    
    Returns:
        YOLO model instance
    """
    if model_size is None:
        model_size = YOLO_MODEL_SIZE
    if pretrained is None:
        pretrained = YOLO_PRETRAINED
    if num_classes is None:
        num_classes = YOLO_NUM_CLASSES
    
    # Initialize YOLO model
    if pretrained:
        # Load pretrained model (COCO weights)
        model = YOLO(f"{model_size}.pt")
        # Modify for single class if needed
        if num_classes == 1:
            # YOLO models can be fine-tuned for custom classes
            # The model will be adapted during training
            print(f"Initialized {model_size} with pretrained weights")
            print(f"Model will be fine-tuned for {num_classes} class(es): fracture")
    else:
        # Create model from scratch (not recommended)
        model = YOLO(f"{model_size}.yaml")
        print(f"Initialized {model_size} from scratch")
    
    return model


def load_detection_checkpoint(model_path, model=None):
    """
    Load trained detection model checkpoint
    
    Args:
        model_path: Path to model checkpoint (.pt file)
        model: Optional YOLO model instance (if None, will create new)
    
    Returns:
        Loaded YOLO model
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    
    if model is None:
        # Load model from checkpoint
        model = YOLO(model_path)
    else:
        # Load weights into existing model
        model.load(model_path)
    
    print(f"Loaded detection model from: {model_path}")
    return model


def get_best_model_path():
    """Get path to best model checkpoint"""
    return os.path.join(DETECTION_CHECKPOINT_DIR, DETECTION_BEST_MODEL_NAME)


def get_last_model_path():
    """Get path to last model checkpoint"""
    return os.path.join(DETECTION_CHECKPOINT_DIR, DETECTION_LAST_MODEL_NAME)


if __name__ == "__main__":
    # Test model creation
    print("Testing YOLO model initialization...")
    model = get_yolo_model()
    print(f"Model type: {type(model)}")
    print(f"Model info: {model.info() if hasattr(model, 'info') else 'N/A'}")

