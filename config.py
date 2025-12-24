"""
Configuration file for wrist X-ray classification model
"""
import os

# Dataset paths
DATA_ROOT = "MURA-v1.1"
TRAIN_CSV = os.path.join(DATA_ROOT, "train_labeled_studies.csv")
VALID_CSV = os.path.join(DATA_ROOT, "valid_labeled_studies.csv")
BODY_PART = "XR_WRIST"  # Filter for wrist images only

# Model configuration
MODEL_NAME = "resnet50"  # Options: "resnet50", "densenet121", "efficientnet_b0"
PRETRAINED = True
NUM_CLASSES = 2  # Binary classification: normal (0) vs abnormal (1)

# Training hyperparameters
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
NUM_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
WEIGHT_DECAY = 1e-4
USE_WEIGHTED_LOSS = True  # Use class weights to handle imbalanced dataset

# Image preprocessing
IMAGE_SIZE = 256  # Increased from 224 for better detail capture
NORMALIZE_MEAN = [0.485, 0.456, 0.406]  # ImageNet stats
NORMALIZE_STD = [0.229, 0.224, 0.225]

# Data augmentation
USE_AUGMENTATION = True
ROTATION_DEGREES = 15
HORIZONTAL_FLIP_PROB = 0.5

# Training settings
DEVICE = "cuda"  # Will use CPU if CUDA not available
NUM_WORKERS = 4  # DataLoader workers
PIN_MEMORY = True

# Output paths
CHECKPOINT_DIR = "checkpoints"
LOG_DIR = "logs"
BEST_MODEL_NAME = "best_wrist_model.pth"
LAST_MODEL_NAME = "last_wrist_model.pth"

# Create directories if they don't exist
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Random seed for reproducibility
RANDOM_SEED = 42

# ============================================================================
# OBJECT DETECTION CONFIGURATION (YOLO)
# ============================================================================

# YOLO Model configuration
YOLO_MODEL_SIZE = "yolov8n"  # Options: "yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"
YOLO_PRETRAINED = True  # Use pretrained COCO weights
YOLO_NUM_CLASSES = 1  # Single class: fracture
YOLO_CLASS_NAMES = ["fracture"]  # Class names for detection

# Detection thresholds
YOLO_CONFIDENCE_THRESHOLD = 0.25  # Minimum confidence for detection
YOLO_IOU_THRESHOLD = 0.45  # IoU threshold for NMS
YOLO_MAX_DETECTIONS = 100  # Maximum number of detections per image

# YOLO Training hyperparameters
YOLO_BATCH_SIZE = 16
YOLO_LEARNING_RATE = 0.01
YOLO_NUM_EPOCHS = 100
YOLO_IMAGE_SIZE = 640  # YOLO standard input size
YOLO_PATIENCE = 50  # Early stopping patience

# Annotation paths (CSV format: image_path, x_min, y_min, x_max, y_max)
ANNOTATIONS_CSV_TRAIN = "annotations_train.csv"  # Update with your annotation file path
ANNOTATIONS_CSV_VALID = "annotations_valid.csv"  # Update with your annotation file path

# Detection output paths
DETECTION_CHECKPOINT_DIR = "checkpoints_detection"
DETECTION_LOG_DIR = "logs_detection"
DETECTION_BEST_MODEL_NAME = "best_fracture_detection.pt"
DETECTION_LAST_MODEL_NAME = "last_fracture_detection.pt"

# Create detection directories if they don't exist
os.makedirs(DETECTION_CHECKPOINT_DIR, exist_ok=True)
os.makedirs(DETECTION_LOG_DIR, exist_ok=True)

# YOLO data augmentation (handled by ultralytics, but configurable)
YOLO_AUGMENTATION = True
YOLO_HFLIP_PROB = 0.5  # Horizontal flip probability
YOLO_MOSAIC = 1.0  # Mosaic augmentation probability
YOLO_MIXUP = 0.1  # Mixup augmentation probability

