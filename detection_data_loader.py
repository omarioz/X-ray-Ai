"""
Custom dataset class for wrist X-ray fracture detection with bounding boxes
Converts CSV annotations to YOLO format
"""
import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from pathlib import Path


class FractureDetectionDataset(Dataset):
    """
    Dataset for fracture detection with bounding boxes.
    Reads CSV annotations and converts to YOLO format.
    
    CSV format expected: image_path, x_min, y_min, x_max, y_max
    """
    
    def __init__(self, annotations_csv, data_root=None, transform=None):
        """
        Args:
            annotations_csv: Path to CSV file with annotations
            data_root: Root directory for images (if paths in CSV are relative)
            transform: Optional transform to be applied on images and boxes
        """
        self.data_root = data_root
        self.transform = transform
        
        # Read CSV annotations
        if not os.path.exists(annotations_csv):
            raise FileNotFoundError(f"Annotation file not found: {annotations_csv}")
        
        df = pd.read_csv(annotations_csv)
        
        # Expected columns: image_path, x_min, y_min, x_max, y_max
        required_cols = ['image_path', 'x_min', 'y_min', 'x_max', 'y_max']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"CSV must contain columns: {required_cols}")
        
        self.annotations = []
        
        for idx, row in df.iterrows():
            image_path = row['image_path']
            
            # Handle relative/absolute paths
            if data_root and not os.path.isabs(image_path):
                image_path = os.path.join(data_root, image_path)
            
            # Normalize path
            image_path = os.path.normpath(image_path)
            
            # Check if image exists
            if not os.path.exists(image_path):
                print(f"Warning: Image not found: {image_path}, skipping...")
                continue
            
            # Get bounding box coordinates
            x_min = float(row['x_min'])
            y_min = float(row['y_min'])
            x_max = float(row['x_max'])
            y_max = float(row['y_max'])
            
            # Validate bounding box
            if x_min >= x_max or y_min >= y_max:
                print(f"Warning: Invalid bbox for {image_path}, skipping...")
                continue
            
            # Load image to get dimensions
            try:
                img = Image.open(image_path).convert('RGB')
                img_width, img_height = img.size
            except Exception as e:
                print(f"Warning: Could not load image {image_path}: {e}, skipping...")
                continue
            
            # Validate bbox coordinates are within image bounds
            x_min = max(0, min(x_min, img_width))
            y_min = max(0, min(y_min, img_height))
            x_max = max(x_min + 1, min(x_max, img_width))
            y_max = max(y_min + 1, min(y_max, img_height))
            
            # Convert to YOLO format (normalized: class_id, x_center, y_center, width, height)
            x_center = (x_min + x_max) / 2.0 / img_width
            y_center = (y_min + y_max) / 2.0 / img_height
            width = (x_max - x_min) / img_width
            height = (y_max - y_min) / img_height
            
            # Class ID: 0 for fracture (single class detection)
            class_id = 0
            
            self.annotations.append({
                'image_path': image_path,
                'bbox_yolo': [class_id, x_center, y_center, width, height],
                'bbox_abs': [x_min, y_min, x_max, y_max],
                'image_size': (img_width, img_height)
            })
        
        print(f"Loaded {len(self.annotations)} annotated images from {annotations_csv}")
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        """
        Returns:
            image: PIL Image or transformed tensor
            target: Dictionary with 'boxes' and 'labels' for YOLO format
        """
        ann = self.annotations[idx]
        image_path = ann['image_path']
        bbox_yolo = ann['bbox_yolo']
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (640, 640), color='black')
        
        # Prepare target in YOLO format
        # YOLO expects: boxes as tensor [N, 4] in format [x_center, y_center, width, height] (normalized)
        # and labels as tensor [N]
        boxes = torch.tensor([[bbox_yolo[1], bbox_yolo[2], bbox_yolo[3], bbox_yolo[4]]], dtype=torch.float32)
        labels = torch.tensor([bbox_yolo[0]], dtype=torch.long)
        
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_path': image_path
        }
        
        # Apply transforms if provided
        if self.transform:
            image, target = self.transform(image, target)
        
        return image, target
    
    def get_image_info(self, idx):
        """Get original image information without loading"""
        return self.annotations[idx]


def create_yolo_dataset_structure(annotations_csv, output_dir, data_root=None):
    """
    Create YOLO dataset structure from CSV annotations.
    YOLO expects:
    - images/train/ and images/val/
    - labels/train/ and labels/val/
    - Each label file: one line per object: class_id x_center y_center width height (normalized)
    
    Args:
        annotations_csv: Path to CSV file
        output_dir: Output directory for YOLO dataset
        data_root: Root directory for source images
    """
    dataset = FractureDetectionDataset(annotations_csv, data_root)
    
    # Create directory structure
    images_dir = os.path.join(output_dir, 'images')
    labels_dir = os.path.join(output_dir, 'labels')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    # Group annotations by image (to handle multiple bounding boxes per image)
    from collections import defaultdict
    image_annotations = defaultdict(list)
    
    for ann in dataset.annotations:
        image_path = ann['image_path']
        image_annotations[image_path].append(ann['bbox_yolo'])
    
    # Process each unique image
    import shutil
    for image_path, bboxes in image_annotations.items():
        # Get image filename
        image_filename = os.path.basename(image_path)
        label_filename = os.path.splitext(image_filename)[0] + '.txt'
        
        # Copy image (or create symlink)
        output_image_path = os.path.join(images_dir, image_filename)
        if not os.path.exists(output_image_path):
            shutil.copy2(image_path, output_image_path)
        
        # Write label file with all bounding boxes for this image
        label_path = os.path.join(labels_dir, label_filename)
        with open(label_path, 'w') as f:
            for bbox_yolo in bboxes:
                # Format: class_id x_center y_center width height
                f.write(f"{int(bbox_yolo[0])} {bbox_yolo[1]:.6f} {bbox_yolo[2]:.6f} {bbox_yolo[3]:.6f} {bbox_yolo[4]:.6f}\n")
    
    print(f"Created YOLO dataset structure in {output_dir}")
    print(f"Images: {images_dir}")
    print(f"Labels: {labels_dir}")
    print(f"Processed {len(image_annotations)} unique images with {len(dataset.annotations)} total annotations")


if __name__ == "__main__":
    # Example usage
    import sys
    if len(sys.argv) < 2:
        print("Usage: python detection_data_loader.py <annotations_csv> [output_dir]")
        sys.exit(1)
    
    annotations_csv = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "yolo_dataset"
    
    create_yolo_dataset_structure(annotations_csv, output_dir)

