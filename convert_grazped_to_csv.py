"""
Convert GRAZPED YOLO labels to CSV annotation format
Creates annotations_train.csv and annotations_valid.csv
"""
import os
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
from sklearn.model_selection import train_test_split

# Configuration
GRAZPED_ROOT = "GRAZPED"
LABELS_DIR = os.path.join(GRAZPED_ROOT, "folder_structure", "yolov5", "labels")
IMAGES_DIRS = [
    os.path.join(GRAZPED_ROOT, "images_part1"),
    os.path.join(GRAZPED_ROOT, "images_part2"),
    os.path.join(GRAZPED_ROOT, "images_part3"),
    os.path.join(GRAZPED_ROOT, "images_part4")
]
DATASET_CSV = os.path.join(GRAZPED_ROOT, "dataset.csv")
OUTPUT_TRAIN_CSV = "annotations_train.csv"
OUTPUT_VALID_CSV = "annotations_valid.csv"
FRACTURE_CLASS_ID = 3  # Class 3 is "fracture" according to meta.yaml
TRAIN_VAL_SPLIT = 0.8  # 80% train, 20% validation
RANDOM_SEED = 42


def find_image_path(filestem):
    """Find image path for a given filestem across all image directories"""
    for img_dir in IMAGES_DIRS:
        img_path = os.path.join(img_dir, f"{filestem}.png")
        if os.path.exists(img_path):
            return img_path
    return None


def yolo_to_xyxy(yolo_coords, img_width, img_height):
    """
    Convert YOLO format (normalized x_center, y_center, width, height) 
    to absolute coordinates (x_min, y_min, x_max, y_max)
    """
    x_center, y_center, width, height = yolo_coords
    
    # Convert to absolute coordinates
    x_center_abs = x_center * img_width
    y_center_abs = y_center * img_height
    width_abs = width * img_width
    height_abs = height * img_height
    
    # Calculate bounding box corners
    x_min = max(0, x_center_abs - width_abs / 2)
    y_min = max(0, y_center_abs - height_abs / 2)
    x_max = min(img_width, x_center_abs + width_abs / 2)
    y_max = min(img_height, y_center_abs + height_abs / 2)
    
    return x_min, y_min, x_max, y_max


def convert_yolo_to_csv():
    """Convert YOLO labels to CSV annotation format"""
    print("=" * 70)
    print("Converting GRAZPED YOLO labels to CSV format")
    print("=" * 70)
    
    # Get all label files
    label_files = list(Path(LABELS_DIR).glob("*.txt"))
    print(f"\nFound {len(label_files)} label files")
    
    annotations = []
    skipped = 0
    
    # Process each label file
    for label_file in label_files:
        filestem = label_file.stem  # filename without extension
        
        # Find corresponding image
        image_path = find_image_path(filestem)
        if image_path is None:
            skipped += 1
            continue
        
        # Load image to get dimensions
        try:
            img = Image.open(image_path).convert('RGB')
            img_width, img_height = img.size
        except Exception as e:
            print(f"Warning: Could not load image {image_path}: {e}")
            skipped += 1
            continue
        
        # Read YOLO label file
        try:
            with open(label_file, 'r') as f:
                lines = f.readlines()
        except Exception as e:
            print(f"Warning: Could not read label file {label_file}: {e}")
            skipped += 1
            continue
        
        # Process each bounding box in the label file
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            
            class_id = int(parts[0])
            
            # Only process fracture detections (class 3)
            if class_id != FRACTURE_CLASS_ID:
                continue
            
            # Parse YOLO coordinates
            yolo_coords = [float(x) for x in parts[1:5]]
            
            # Convert to absolute coordinates
            x_min, y_min, x_max, y_max = yolo_to_xyxy(
                yolo_coords, img_width, img_height
            )
            
            # Validate bounding box
            if x_min >= x_max or y_min >= y_max:
                continue
            
            annotations.append({
                'image_path': image_path,
                'x_min': x_min,
                'y_min': y_min,
                'x_max': x_max,
                'y_max': y_max
            })
    
    print(f"\nProcessed {len(annotations)} fracture annotations")
    print(f"Skipped {skipped} files (image not found or error)")
    
    if len(annotations) == 0:
        print("Error: No annotations found! Check if fracture class ID is correct.")
        return
    
    # Create DataFrame
    df = pd.DataFrame(annotations)
    
    # Create train/val split based on unique images
    unique_images = df['image_path'].unique()
    train_images, val_images = train_test_split(
        unique_images, 
        test_size=1 - TRAIN_VAL_SPLIT, 
        random_state=RANDOM_SEED
    )
    
    # Split annotations
    train_df = df[df['image_path'].isin(train_images)]
    val_df = df[df['image_path'].isin(val_images)]
    
    print(f"\nTrain set: {len(train_df)} annotations from {len(train_images)} images")
    print(f"Validation set: {len(val_df)} annotations from {len(val_images)} images")
    
    # Save CSV files
    train_df.to_csv(OUTPUT_TRAIN_CSV, index=False)
    val_df.to_csv(OUTPUT_VALID_CSV, index=False)
    
    print(f"\nSaved training annotations to: {OUTPUT_TRAIN_CSV}")
    print(f"Saved validation annotations to: {OUTPUT_VALID_CSV}")
    print("=" * 70)
    
    return train_df, val_df


if __name__ == "__main__":
    convert_yolo_to_csv()

