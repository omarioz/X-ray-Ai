"""
Evaluation script for fracture detection model
"""
import os
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from config import (
    YOLO_CONFIDENCE_THRESHOLD,
    YOLO_IOU_THRESHOLD,
    YOLO_IMAGE_SIZE,
    DETECTION_CHECKPOINT_DIR,
    DETECTION_BEST_MODEL_NAME,
    DETECTION_LOG_DIR,
    YOLO_CLASS_NAMES,
    ANNOTATIONS_CSV_VALID,
    DATA_ROOT
)
from detection_model import get_yolo_model, load_detection_checkpoint, get_best_model_path
from detection_utils import (
    format_detection_results,
    draw_bounding_boxes_matplotlib,
    visualize_detections_grid
)
from detection_data_loader import FractureDetectionDataset
import matplotlib.pyplot as plt


def evaluate_model(model_path=None,
                  annotations_csv=None,
                  conf_threshold=None,
                  iou_threshold=None,
                  imgsz=None,
                  num_samples=50,
                  save_visualizations=True):
    """
    Evaluate detection model on validation set
    
    Args:
        model_path: Path to model checkpoint
        annotations_csv: Path to validation annotations CSV
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        imgsz: Image size for inference
        num_samples: Number of sample images to visualize
        save_visualizations: Whether to save visualization images
    
    Returns:
        Dictionary with evaluation metrics
    """
    if model_path is None:
        model_path = get_best_model_path()
    
    if annotations_csv is None:
        annotations_csv = ANNOTATIONS_CSV_VALID
    
    if conf_threshold is None:
        conf_threshold = YOLO_CONFIDENCE_THRESHOLD
    if iou_threshold is None:
        iou_threshold = YOLO_IOU_THRESHOLD
    if imgsz is None:
        imgsz = YOLO_IMAGE_SIZE
    
    print("=" * 70)
    print("Fracture Detection Model Evaluation")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Annotations: {annotations_csv}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"IoU threshold: {iou_threshold}")
    print("=" * 70)
    
    # Load model
    print(f"\nLoading model from {model_path}...")
    model = load_detection_checkpoint(model_path)
    model.conf = conf_threshold
    model.iou = iou_threshold
    
    # Load validation dataset
    print(f"\nLoading validation dataset from {annotations_csv}...")
    if not os.path.exists(annotations_csv):
        print(f"Warning: Annotation file not found: {annotations_csv}")
        print("Skipping dataset-based evaluation. Use model.val() for built-in validation.")
        return None
    
    val_dataset = FractureDetectionDataset(annotations_csv, DATA_ROOT)
    print(f"Loaded {len(val_dataset)} validation images")
    
    # Run validation using YOLO's built-in validation
    print("\nRunning validation...")
    # Create YOLO dataset structure if needed for validation
    yolo_data_yaml = None
    if os.path.exists("yolo_dataset/fracture_data.yaml"):
        yolo_data_yaml = "yolo_dataset/fracture_data.yaml"
    
    if yolo_data_yaml and os.path.exists(yolo_data_yaml):
        metrics = model.val(data=yolo_data_yaml, imgsz=imgsz, conf=conf_threshold, iou=iou_threshold)
        print("\nValidation Metrics:")
        print(f"  mAP50: {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall: {metrics.box.mr:.4f}")
    else:
        print("YOLO data YAML not found. Running inference on individual images...")
        metrics = None
    
    # Run inference on sample images for visualization
    print(f"\nRunning inference on {min(num_samples, len(val_dataset))} sample images...")
    all_images = []
    all_detections = []
    all_ground_truth = []
    
    if len(val_dataset) > 0:
        for idx in range(min(num_samples, len(val_dataset))):
            ann = val_dataset.get_image_info(idx)
            image_path = ann['image_path']
            
            # Load image
            image = Image.open(image_path).convert('RGB')
            image_np = np.array(image)
            
            # Run inference
            results = model.predict(
                image_path,
                imgsz=imgsz,
                conf=conf_threshold,
                iou=iou_threshold,
                verbose=False
            )
            
            # Format results
            detections = format_detection_results(results[0], conf_threshold)
            
            # Get ground truth
            gt_bbox = ann['bbox_abs']
            gt_detection = {
                'bbox': gt_bbox,
                'confidence': 1.0,
                'class': 0,
                'class_name': 'fracture'
            }
            
            all_images.append(image_np)
            all_detections.append(detections)
            all_ground_truth.append([gt_detection])
    else:
        # If CSV dataset is empty, try to get images from YOLO dataset or GRAZPED
        print("CSV dataset is empty. Trying to get sample images from available datasets...")
        import glob
        
        # Try YOLO dataset first
        yolo_val_images_dir = "yolo_dataset/val/images"
        image_files = []
        
        if os.path.exists(yolo_val_images_dir):
            image_files = glob.glob(os.path.join(yolo_val_images_dir, "*.png"))[:num_samples]
            print(f"Found {len(image_files)} images in YOLO dataset")
        
        # If not enough images, try GRAZPED folders
        if len(image_files) < num_samples:
            grazped_folders = [
                "GRAZPED/images_part1",
                "GRAZPED/images_part2", 
                "GRAZPED/images_part3",
                "GRAZPED/images_part4"
            ]
            
            for folder in grazped_folders:
                if os.path.exists(folder) and len(image_files) < num_samples:
                    folder_images = glob.glob(os.path.join(folder, "*.png"))
                    needed = num_samples - len(image_files)
                    image_files.extend(folder_images[:needed])
            
            if len(image_files) > 0:
                print(f"Found {len(image_files)} total images (including GRAZPED)")
        
        # Process images
        for image_path in image_files:
            try:
                # Load image
                image = Image.open(image_path).convert('RGB')
                image_np = np.array(image)
                img_width, img_height = image.size
                
                # Run inference
                results = model.predict(
                    image_path,
                    imgsz=imgsz,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    verbose=False
                )
                
                # Format results
                detections = format_detection_results(results[0], conf_threshold)
                
                # Try to load ground truth from YOLO label if available
                gt_detections = []
                label_path = None
                
                # Check for YOLO label in yolo_dataset
                rel_path = os.path.relpath(image_path, "yolo_dataset/val/images")
                if os.path.exists(os.path.join("yolo_dataset/val/labels", rel_path.replace(".png", ".txt"))):
                    label_path = os.path.join("yolo_dataset/val/labels", rel_path.replace(".png", ".txt"))
                # Check for GRAZPED YOLO label
                elif "GRAZPED" in image_path:
                    filename = os.path.basename(image_path)
                    label_filename = filename.replace(".png", ".txt")
                    label_path = os.path.join("GRAZPED/folder_structure/yolov5/labels", label_filename)
                
                # Load ground truth from YOLO label file
                if label_path and os.path.exists(label_path):
                    with open(label_path, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                class_id = int(parts[0])
                                # Only use fracture class (class 3 in GRAZPED, class 0 in our model)
                                if class_id == 3 or class_id == 0:
                                    x_center = float(parts[1])
                                    y_center = float(parts[2])
                                    width = float(parts[3])
                                    height = float(parts[4])
                                    
                                    # Convert YOLO format to absolute coordinates
                                    x_min = (x_center - width/2) * img_width
                                    y_min = (y_center - height/2) * img_height
                                    x_max = (x_center + width/2) * img_width
                                    y_max = (y_center + height/2) * img_height
                                    
                                    gt_detections.append({
                                        'bbox': [x_min, y_min, x_max, y_max],
                                        'confidence': 1.0,
                                        'class': 0,
                                        'class_name': 'fracture'
                                    })
                
                all_images.append(image_np)
                all_detections.append(detections)
                all_ground_truth.append(gt_detections)
                
            except Exception as e:
                print(f"Warning: Could not process {image_path}: {e}")
                continue
    
    # Visualize results
    if save_visualizations and len(all_images) > 0:
        os.makedirs(DETECTION_LOG_DIR, exist_ok=True)
        
        # Visualize predictions
        print("\nGenerating visualizations...")
        visualize_detections_grid(
            all_images,
            all_detections,
            save_path=os.path.join(DETECTION_LOG_DIR, "detection_predictions.png"),
            num_cols=4
        )
        
        # Visualize with ground truth comparison (only if we have ground truth)
        if len(all_ground_truth) > 0 and any(len(gt) > 0 for gt in all_ground_truth):
            print("Generating ground truth comparison...")
            visualize_comparison(
                all_images,
                all_detections,
                all_ground_truth,
                save_path=os.path.join(DETECTION_LOG_DIR, "detection_comparison.png")
            )
        else:
            print("Skipping ground truth comparison (no ground truth available)")
    elif save_visualizations and len(all_images) == 0:
        print("Skipping visualizations: No images available for visualization")
    
    # Calculate detection statistics
    print("\n" + "=" * 70)
    print("Detection Statistics")
    print("=" * 70)
    
    total_detections = sum(len(dets) for dets in all_detections)
    images_with_detections = sum(1 for dets in all_detections if len(dets) > 0)
    avg_confidence = np.mean([
        det['confidence'] for dets in all_detections for det in dets
    ]) if total_detections > 0 else 0.0
    
    print(f"Total images evaluated: {len(all_images)}")
    print(f"Images with detections: {images_with_detections} ({100*images_with_detections/len(all_images):.1f}%)")
    print(f"Total detections: {total_detections}")
    print(f"Average detections per image: {total_detections/len(all_images):.2f}")
    print(f"Average confidence: {avg_confidence:.4f}")
    
    if metrics:
        print(f"\nYOLO Validation Metrics:")
        print(f"  mAP@0.5: {metrics.box.map50:.4f}")
        print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall: {metrics.box.mr:.4f}")
    
    print("=" * 70)
    
    return {
        'metrics': metrics,
        'total_images': len(all_images),
        'images_with_detections': images_with_detections,
        'total_detections': total_detections,
        'avg_confidence': avg_confidence
    }


def visualize_comparison(images, predictions, ground_truths, save_path=None, num_cols=3):
    """
    Visualize predictions alongside ground truth
    
    Args:
        images: List of images as numpy arrays
        predictions: List of prediction detections
        ground_truths: List of ground truth detections
        save_path: Path to save figure
        num_cols: Number of columns in grid
    """
    num_images = len(images)
    
    # Handle empty image list
    if num_images == 0:
        print("Warning: No images to visualize for comparison")
        return
    
    num_rows = (num_images + num_cols - 1) // num_cols
    
    fig, axes = plt.subplots(num_rows, num_cols * 2, figsize=(20, 6 * num_rows))
    if num_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_images):
        row = idx // num_cols
        col_pred = (idx % num_cols) * 2
        col_gt = col_pred + 1
        
        # Prediction subplot
        ax_pred = axes[row, col_pred] if num_rows > 1 else axes[col_pred]
        if len(images[idx].shape) == 2:
            ax_pred.imshow(images[idx], cmap='gray')
        else:
            ax_pred.imshow(images[idx])
        
        # Draw predictions (red)
        for det in predictions[idx]:
            bbox = det['bbox']
            x_min, y_min, x_max, y_max = bbox
            width = x_max - x_min
            height = y_max - y_min
            rect = plt.Rectangle(
                (x_min, y_min), width, height,
                linewidth=2, edgecolor='red', facecolor='none', linestyle='--'
            )
            ax_pred.add_patch(rect)
            ax_pred.text(x_min, y_min - 5, f"Pred: {det['confidence']:.2f}",
                        bbox=dict(boxstyle='round', facecolor='red', alpha=0.7),
                        fontsize=8, color='white')
        
        ax_pred.set_title(f"Predictions (Image {idx+1})", fontsize=10)
        ax_pred.axis('off')
        
        # Ground truth subplot
        ax_gt = axes[row, col_gt] if num_rows > 1 else axes[col_gt]
        if len(images[idx].shape) == 2:
            ax_gt.imshow(images[idx], cmap='gray')
        else:
            ax_gt.imshow(images[idx])
        
        # Draw ground truth (green)
        for det in ground_truths[idx]:
            bbox = det['bbox']
            x_min, y_min, x_max, y_max = bbox
            width = x_max - x_min
            height = y_max - y_min
            rect = plt.Rectangle(
                (x_min, y_min), width, height,
                linewidth=2, edgecolor='green', facecolor='none'
            )
            ax_gt.add_patch(rect)
            ax_gt.text(x_min, y_min - 5, "GT",
                      bbox=dict(boxstyle='round', facecolor='green', alpha=0.7),
                      fontsize=8, color='white')
        
        ax_gt.set_title(f"Ground Truth (Image {idx+1})", fontsize=10)
        ax_gt.axis('off')
    
    # Hide empty subplots
    for idx in range(num_images, num_rows * num_cols):
        row = idx // num_cols
        col_pred = (idx % num_cols) * 2
        col_gt = col_pred + 1
        if num_rows > 1:
            axes[row, col_pred].axis('off')
            axes[row, col_gt].axis('off')
        else:
            axes[col_pred].axis('off')
            axes[col_gt].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison visualization saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate fracture detection model')
    parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint')
    parser.add_argument('--annotations', type=str, default=None, help='Path to validation annotations CSV')
    parser.add_argument('--conf', type=float, default=None, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=None, help='IoU threshold')
    parser.add_argument('--imgsz', type=int, default=None, help='Image size')
    parser.add_argument('--samples', type=int, default=50, help='Number of sample images to visualize')
    parser.add_argument('--no-viz', action='store_true', help='Skip visualization generation')
    
    args = parser.parse_args()
    
    evaluate_model(
        model_path=args.model,
        annotations_csv=args.annotations,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        imgsz=args.imgsz,
        num_samples=args.samples,
        save_visualizations=not args.no_viz
    )

