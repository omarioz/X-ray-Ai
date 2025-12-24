"""
Utility functions for fracture detection visualization and processing
"""
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Tuple, Optional
from config import YOLO_CLASS_NAMES, YOLO_CONFIDENCE_THRESHOLD


def draw_bounding_boxes_pil(image: Image.Image, 
                            boxes: List[List[float]], 
                            confidences: List[float],
                            labels: Optional[List[str]] = None,
                            colors: Optional[List[Tuple[int, int, int]]] = None) -> Image.Image:
    """
    Draw bounding boxes on PIL Image
    
    Args:
        image: PIL Image
        boxes: List of bounding boxes in format [x_min, y_min, x_max, y_max]
        confidences: List of confidence scores
        labels: Optional list of label strings
        colors: Optional list of RGB colors for boxes
    
    Returns:
        PIL Image with bounding boxes drawn
    """
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)
    
    # Default color (red)
    default_color = (255, 0, 0)
    
    # Try to load a font
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        except:
            font = ImageFont.load_default()
    
    for i, (box, conf) in enumerate(zip(boxes, confidences)):
        x_min, y_min, x_max, y_max = box
        
        # Get color for this box
        if colors and i < len(colors):
            color = colors[i]
        else:
            # Color based on confidence (green = high, red = low)
            color_intensity = int(255 * conf)
            color = (255 - color_intensity, color_intensity, 0)
        
        # Draw rectangle
        draw.rectangle([x_min, y_min, x_max, y_max], outline=color, width=3)
        
        # Prepare label text
        label_text = f"{conf:.2f}"
        if labels and i < len(labels):
            label_text = f"{labels[i]}: {label_text}"
        elif YOLO_CLASS_NAMES:
            label_text = f"{YOLO_CLASS_NAMES[0]}: {label_text}"
        
        # Draw label background
        bbox = draw.textbbox((x_min, y_min - 20), label_text, font=font)
        draw.rectangle(bbox, fill=color)
        draw.text((x_min, y_min - 20), label_text, fill=(255, 255, 255), font=font)
    
    return img_copy


def draw_bounding_boxes_matplotlib(image: np.ndarray,
                                   boxes: List[List[float]],
                                   confidences: List[float],
                                   labels: Optional[List[str]] = None,
                                   ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Draw bounding boxes using matplotlib
    
    Args:
        image: Image as numpy array (H, W, C) or (H, W) for grayscale
        boxes: List of bounding boxes [x_min, y_min, x_max, y_max]
        confidences: List of confidence scores
        labels: Optional list of label strings
        ax: Optional matplotlib axes (if None, creates new figure)
    
    Returns:
        matplotlib axes with image and boxes
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Display image
    if len(image.shape) == 2:
        ax.imshow(image, cmap='gray')
    else:
        ax.imshow(image)
    
    # Draw boxes
    for i, (box, conf) in enumerate(zip(boxes, confidences)):
        x_min, y_min, x_max, y_max = box
        width = x_max - x_min
        height = y_max - y_min
        
        # Color based on confidence
        color_intensity = conf
        color = (1 - color_intensity, color_intensity, 0)  # RGB
        
        # Create rectangle
        rect = patches.Rectangle(
            (x_min, y_min), width, height,
            linewidth=2, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)
        
        # Add label
        label_text = f"{conf:.2f}"
        if labels and i < len(labels):
            label_text = f"{labels[i]}: {label_text}"
        elif YOLO_CLASS_NAMES:
            label_text = f"{YOLO_CLASS_NAMES[0]}: {label_text}"
        
        ax.text(x_min, y_min - 5, label_text,
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.7),
                fontsize=10, color='white', weight='bold')
    
    ax.axis('off')
    return ax


def convert_yolo_to_xyxy(boxes_yolo: torch.Tensor, img_width: int, img_height: int) -> torch.Tensor:
    """
    Convert YOLO format boxes to (x_min, y_min, x_max, y_max) format
    
    Args:
        boxes_yolo: Tensor of shape [N, 4] with [x_center, y_center, width, height] (normalized)
        img_width: Image width
        img_height: Image height
    
    Returns:
        Tensor of shape [N, 4] with [x_min, y_min, x_max, y_max] (absolute coordinates)
    """
    if boxes_yolo.numel() == 0:
        return torch.empty((0, 4))
    
    boxes_yolo = boxes_yolo.clone()
    
    # Denormalize
    boxes_yolo[:, 0] *= img_width  # x_center
    boxes_yolo[:, 1] *= img_height  # y_center
    boxes_yolo[:, 2] *= img_width  # width
    boxes_yolo[:, 3] *= img_height  # height
    
    # Convert to xyxy format
    x_min = boxes_yolo[:, 0] - boxes_yolo[:, 2] / 2
    y_min = boxes_yolo[:, 1] - boxes_yolo[:, 3] / 2
    x_max = boxes_yolo[:, 0] + boxes_yolo[:, 2] / 2
    y_max = boxes_yolo[:, 1] + boxes_yolo[:, 3] / 2
    
    boxes_xyxy = torch.stack([x_min, y_min, x_max, y_max], dim=1)
    
    # Clip to image bounds
    boxes_xyxy[:, 0] = torch.clamp(boxes_xyxy[:, 0], 0, img_width)
    boxes_xyxy[:, 1] = torch.clamp(boxes_xyxy[:, 1], 0, img_height)
    boxes_xyxy[:, 2] = torch.clamp(boxes_xyxy[:, 2], 0, img_width)
    boxes_xyxy[:, 3] = torch.clamp(boxes_xyxy[:, 3], 0, img_height)
    
    return boxes_xyxy


def format_detection_results(results, conf_threshold: Optional[float] = None) -> List[dict]:
    """
    Format YOLO detection results into a list of dictionaries
    
    Args:
        results: YOLO results object (from model.predict())
        conf_threshold: Confidence threshold (uses config default if None)
    
    Returns:
        List of detection dictionaries with keys: bbox, confidence, class
    """
    if conf_threshold is None:
        conf_threshold = YOLO_CONFIDENCE_THRESHOLD
    
    detections = []
    
    # YOLO results contain boxes, scores, and class_ids
    if hasattr(results, 'boxes'):
        boxes = results.boxes
        
        # Get data
        if len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()  # [x_min, y_min, x_max, y_max]
            conf = boxes.conf.cpu().numpy()  # confidence scores
            cls = boxes.cls.cpu().numpy().astype(int)  # class IDs
            
            for i in range(len(boxes)):
                if conf[i] >= conf_threshold:
                    detections.append({
                        'bbox': xyxy[i].tolist(),  # [x_min, y_min, x_max, y_max]
                        'confidence': float(conf[i]),
                        'class': int(cls[i]),
                        'class_name': YOLO_CLASS_NAMES[cls[i]] if cls[i] < len(YOLO_CLASS_NAMES) else 'unknown'
                    })
    
    return detections


def visualize_detections_grid(images: List[np.ndarray],
                             detections_list: List[List[dict]],
                             save_path: Optional[str] = None,
                             num_cols: int = 4,
                             figsize: Tuple[int, int] = (16, 12)):
    """
    Visualize multiple images with detections in a grid
    
    Args:
        images: List of images as numpy arrays
        detections_list: List of detection results (one per image)
        save_path: Optional path to save figure
        num_cols: Number of columns in grid
        figsize: Figure size
    """
    num_images = len(images)
    
    # Handle empty image list
    if num_images == 0:
        print("Warning: No images to visualize")
        return
    
    num_rows = (num_images + num_cols - 1) // num_cols
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    if num_rows == 1:
        axes = axes.reshape(1, -1) if num_images > 1 else np.array([[axes]])
    elif num_images == 1:
        axes = np.array([[axes]])
    
    for idx in range(num_images):
        row = idx // num_cols
        col = idx % num_cols
        ax = axes[row, col] if num_rows > 1 else axes[col]
        
        # Display image
        if len(images[idx].shape) == 2:
            ax.imshow(images[idx], cmap='gray')
        else:
            ax.imshow(images[idx])
        
        # Draw detections
        if idx < len(detections_list):
            detections = detections_list[idx]
            for det in detections:
                bbox = det['bbox']
                conf = det['confidence']
                
                x_min, y_min, x_max, y_max = bbox
                width = x_max - x_min
                height = y_max - y_min
                
                # Color based on confidence
                color_intensity = conf
                color = (1 - color_intensity, color_intensity, 0)
                
                rect = patches.Rectangle(
                    (x_min, y_min), width, height,
                    linewidth=2, edgecolor=color, facecolor='none'
                )
                ax.add_patch(rect)
                
                label_text = f"{det.get('class_name', 'fracture')}: {conf:.2f}"
                ax.text(x_min, y_min - 5, label_text,
                       bbox=dict(boxstyle='round', facecolor=color, alpha=0.7),
                       fontsize=8, color='white', weight='bold')
        
        ax.axis('off')
    
    # Hide empty subplots
    for idx in range(num_images, num_rows * num_cols):
        row = idx // num_cols
        col = idx % num_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()

