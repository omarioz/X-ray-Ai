"""
Custom dataset class for MURA wrist X-ray images
"""
import os
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
import torch


class MURAWristDataset(Dataset):
    """
    Custom dataset for MURA wrist X-ray images.
    Reads study-level labels from CSV and maps them to individual images.
    """
    
    def __init__(self, csv_path, data_root, body_part="XR_WRIST", transform=None):
        """
        Args:
            csv_path: Path to labeled_studies CSV file
            data_root: Root directory of MURA dataset
            body_part: Body part to filter (default: XR_WRIST)
            transform: Optional transform to be applied on images
        """
        self.data_root = data_root
        self.transform = transform
        self.body_part = body_part
        
        # Read CSV file
        self.studies = []
        with open(csv_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                # Parse: path_to_study_directory/,label
                parts = line.rsplit(',', 1)
                if len(parts) != 2:
                    continue
                
                study_path, label = parts
                label = int(label)
                
                # Filter for wrist images only
                if body_part in study_path:
                    # Remove trailing comma and ensure path is correct
                    study_path = study_path.rstrip(',')
                    self.studies.append((study_path, label))
        
        # Build image list with labels
        self.images = []
        self.labels = []
        
        for study_path, label in self.studies:
            # The CSV path already includes MURA-v1.1, so use it directly
            # Remove trailing slash if present
            study_path = study_path.rstrip('/').rstrip('\\')
            full_study_path = study_path
            
            # Check if study directory exists
            if not os.path.isdir(full_study_path):
                # Try with data_root prefix if direct path doesn't work
                full_study_path = os.path.join(data_root, study_path.replace(f"{data_root}/", "").replace(f"{data_root}\\", ""))
                if not os.path.isdir(full_study_path):
                    continue
            
            # Get all images in the study directory
            try:
                image_files = [f for f in os.listdir(full_study_path) 
                             if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                
                for img_file in image_files:
                    img_path = os.path.join(full_study_path, img_file)
                    self.images.append(img_path)
                    self.labels.append(label)
            except Exception as e:
                print(f"Warning: Could not read study {full_study_path}: {e}")
                continue
        
        print(f"Loaded {len(self.images)} images from {len(self.studies)} studies")
        print(f"Class distribution: Normal={sum(1 for l in self.labels if l == 0)}, "
              f"Abnormal={sum(1 for l in self.labels if l == 1)}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        """
        Returns:
            image: PIL Image or transformed tensor
            label: int (0=normal, 1=abnormal)
        """
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), color='black')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Convert label to tensor
        label = torch.tensor(label, dtype=torch.long)
        
        return image, label

