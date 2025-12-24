"""
Training script for wrist fracture detection using YOLO
"""
import os
import yaml
from pathlib import Path
from config import (
    YOLO_MODEL_SIZE,
    YOLO_PRETRAINED,
    YOLO_NUM_CLASSES,
    YOLO_CLASS_NAMES,
    YOLO_BATCH_SIZE,
    YOLO_LEARNING_RATE,
    YOLO_NUM_EPOCHS,
    YOLO_IMAGE_SIZE,
    YOLO_PATIENCE,
    ANNOTATIONS_CSV_TRAIN,
    ANNOTATIONS_CSV_VALID,
    DATA_ROOT,
    DETECTION_CHECKPOINT_DIR,
    DETECTION_LOG_DIR,
    DETECTION_BEST_MODEL_NAME,
    DETECTION_LAST_MODEL_NAME,
    RANDOM_SEED,
    YOLO_AUGMENTATION,
    YOLO_HFLIP_PROB,
    YOLO_MOSAIC,
    YOLO_MIXUP
)
from detection_model import get_yolo_model
from detection_data_loader import create_yolo_dataset_structure


def create_yolo_data_yaml(train_images_dir: str,
                          val_images_dir: str,
                          num_classes: int,
                          class_names: list,
                          output_path: str = "fracture_data.yaml"):
    """
    Create YOLO data configuration YAML file
    
    Args:
        train_images_dir: Path to training images directory
        val_images_dir: Path to validation images directory
        num_classes: Number of classes
        class_names: List of class names
        output_path: Output YAML file path
    """
    data_config = {
        'path': os.path.dirname(train_images_dir),  # Dataset root
        'train': os.path.relpath(train_images_dir, os.path.dirname(train_images_dir)),
        'val': os.path.relpath(val_images_dir, os.path.dirname(train_images_dir)),
        'nc': num_classes,
        'names': class_names
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    
    print(f"Created YOLO data config: {output_path}")
    return output_path


def train_yolo_model(data_yaml: str = None,
                    model_size: str = None,
                    epochs: int = None,
                    batch_size: int = None,
                    imgsz: int = None,
                    lr0: float = None,
                    patience: int = None,
                    project: str = None,
                    name: str = None,
                    exist_ok: bool = True):
    """
    Train YOLO model for fracture detection
    
    Args:
        data_yaml: Path to YOLO data YAML file
        model_size: YOLO model size
        epochs: Number of training epochs
        batch_size: Batch size
        imgsz: Image size
        lr0: Initial learning rate
        patience: Early stopping patience
        project: Project directory for outputs
        name: Experiment name
        exist_ok: Whether to overwrite existing experiment
    
    Returns:
        Trained model
    """
    # Use config defaults if not provided
    if data_yaml is None:
        # Create YOLO dataset structure if needed
        yolo_dataset_dir = "yolo_dataset"
        train_images_dir = os.path.join(yolo_dataset_dir, "images", "train")
        val_images_dir = os.path.join(yolo_dataset_dir, "images", "val")
        
        # Check if dataset structure exists
        if not os.path.exists(train_images_dir) or not os.path.exists(val_images_dir):
            print("Creating YOLO dataset structure from CSV annotations...")
            if os.path.exists(ANNOTATIONS_CSV_TRAIN):
                create_yolo_dataset_structure(
                    ANNOTATIONS_CSV_TRAIN,
                    os.path.join(yolo_dataset_dir, "train"),
                    None  # CSV paths are already relative to project root
                )
            if os.path.exists(ANNOTATIONS_CSV_VALID):
                create_yolo_dataset_structure(
                    ANNOTATIONS_CSV_VALID,
                    os.path.join(yolo_dataset_dir, "val"),
                    None  # CSV paths are already relative to project root
                )
            
            # Update paths
            train_images_dir = os.path.join(yolo_dataset_dir, "train", "images")
            val_images_dir = os.path.join(yolo_dataset_dir, "val", "images")
        
        # Create data YAML
        data_yaml = create_yolo_data_yaml(
            train_images_dir,
            val_images_dir,
            YOLO_NUM_CLASSES,
            YOLO_CLASS_NAMES,
            os.path.join(yolo_dataset_dir, "fracture_data.yaml")
        )
    
    if model_size is None:
        model_size = YOLO_MODEL_SIZE
    if epochs is None:
        epochs = YOLO_NUM_EPOCHS
    if batch_size is None:
        batch_size = YOLO_BATCH_SIZE
    if imgsz is None:
        imgsz = YOLO_IMAGE_SIZE
    if lr0 is None:
        lr0 = YOLO_LEARNING_RATE
    if patience is None:
        patience = YOLO_PATIENCE
    if project is None:
        project = DETECTION_LOG_DIR
    if name is None:
        name = "fracture_detection"
    
    print("=" * 70)
    print("Wrist Fracture Detection - YOLO Training")
    print("=" * 70)
    print(f"Model: {model_size}")
    print(f"Data config: {data_yaml}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {imgsz}")
    print(f"Learning rate: {lr0}")
    print(f"Patience: {patience}")
    print("=" * 70)
    
    # Check for existing checkpoint to resume training
    last_checkpoint_path = os.path.join(project, name, "weights", "last.pt")
    checkpoint_dir_last = os.path.join(DETECTION_CHECKPOINT_DIR, DETECTION_LAST_MODEL_NAME)
    
    # Initialize model - resume from checkpoint if available
    if os.path.exists(last_checkpoint_path):
        print(f"\nFound checkpoint: {last_checkpoint_path}")
        print("Resuming training from checkpoint...")
        from ultralytics import YOLO
        model = YOLO(last_checkpoint_path)
    elif os.path.exists(checkpoint_dir_last):
        print(f"\nFound checkpoint: {checkpoint_dir_last}")
        print("Resuming training from checkpoint...")
        from ultralytics import YOLO
        model = YOLO(checkpoint_dir_last)
    else:
        print(f"\nInitializing {model_size} model...")
        model = get_yolo_model(model_size, YOLO_PRETRAINED, YOLO_NUM_CLASSES)
    
    # Train the model
    print(f"\nStarting training...")
    # Use workers=0 on Windows to avoid multiprocessing issues
    import platform
    workers = 0 if platform.system() == 'Windows' else 4
    
    # Determine if we should resume training
    resume_training = os.path.exists(last_checkpoint_path) or os.path.exists(checkpoint_dir_last)
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        lr0=lr0,
        patience=patience,
        project=project,
        name=name,
        exist_ok=exist_ok,
        resume=resume_training,  # Resume training from last checkpoint
        seed=RANDOM_SEED,
        workers=workers,  # Set to 0 on Windows to avoid multiprocessing issues
        hsv_h=0.015 if YOLO_AUGMENTATION else 0.0,  # Hue augmentation
        hsv_s=0.7 if YOLO_AUGMENTATION else 0.0,     # Saturation augmentation
        hsv_v=0.4 if YOLO_AUGMENTATION else 0.0,     # Value augmentation
        degrees=0.0,  # Rotation (YOLO handles this)
        translate=0.1 if YOLO_AUGMENTATION else 0.0,
        scale=0.5 if YOLO_AUGMENTATION else 0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=YOLO_HFLIP_PROB if YOLO_AUGMENTATION else 0.0,
        mosaic=YOLO_MOSAIC if YOLO_AUGMENTATION else 0.0,
        mixup=YOLO_MIXUP if YOLO_AUGMENTATION else 0.0,
        copy_paste=0.0,
        save=True,
        save_period=10,  # Save checkpoint every 10 epochs
        val=True,  # Validate during training
        plots=True,  # Generate training plots
        verbose=True
    )
    
    # Save best model to checkpoint directory
    best_model_path = os.path.join(project, name, "weights", "best.pt")
    if os.path.exists(best_model_path):
        import shutil
        dest_path = os.path.join(DETECTION_CHECKPOINT_DIR, DETECTION_BEST_MODEL_NAME)
        os.makedirs(DETECTION_CHECKPOINT_DIR, exist_ok=True)
        shutil.copy2(best_model_path, dest_path)
        print(f"\nBest model saved to: {dest_path}")
    
    last_model_path = os.path.join(project, name, "weights", "last.pt")
    if os.path.exists(last_model_path):
        import shutil
        dest_path = os.path.join(DETECTION_CHECKPOINT_DIR, DETECTION_LAST_MODEL_NAME)
        shutil.copy2(last_model_path, dest_path)
        print(f"Last model saved to: {dest_path}")
    
    print("\n" + "=" * 70)
    print("Training completed!")
    print("=" * 70)
    print(f"\nResults saved to: {os.path.join(project, name)}")
    print(f"Best model: {os.path.join(DETECTION_CHECKPOINT_DIR, DETECTION_BEST_MODEL_NAME)}")
    
    return model, results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLO model for fracture detection')
    parser.add_argument('--data', type=str, default=None, help='Path to YOLO data YAML file')
    parser.add_argument('--model', type=str, default=None, help='YOLO model size (yolov8n/s/m/l/x)')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=None, help='Batch size')
    parser.add_argument('--imgsz', type=int, default=None, help='Image size')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--patience', type=int, default=None, help='Early stopping patience')
    parser.add_argument('--project', type=str, default=None, help='Project directory')
    parser.add_argument('--name', type=str, default=None, help='Experiment name')
    
    args = parser.parse_args()
    
    train_yolo_model(
        data_yaml=args.data,
        model_size=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr,
        patience=args.patience,
        project=args.project,
        name=args.name
    )

