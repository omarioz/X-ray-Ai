"""
Inference script for fracture detection on single images or batches
"""
import os
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
from config import (
    YOLO_CONFIDENCE_THRESHOLD,
    YOLO_IOU_THRESHOLD,
    YOLO_IMAGE_SIZE,
    DETECTION_CHECKPOINT_DIR,
    DETECTION_BEST_MODEL_NAME,
    DETECTION_LOG_DIR,
    YOLO_CLASS_NAMES
)
from detection_model import get_yolo_model, load_detection_checkpoint, get_best_model_path
from detection_utils import (
    format_detection_results,
    draw_bounding_boxes_pil,
    visualize_detections_grid
)


def load_xray_image(image_path: str) -> Image.Image:
    """
    Load and properly normalize X-ray image for visualization
    
    Args:
        image_path: Path to X-ray image
        
    Returns:
        PIL Image in RGB mode with proper normalization
    """
    image = Image.open(image_path)
    
    # Handle grayscale X-ray images
    if image.mode == 'L':
        # Grayscale image - normalize and enhance contrast
        img_array = np.array(image)
        
        # Normalize to 0-255 range if needed
        if img_array.max() > 255:
            img_array = (img_array / img_array.max() * 255).astype(np.uint8)
        elif img_array.max() <= 1.0:
            img_array = (img_array * 255).astype(np.uint8)
        else:
            img_array = img_array.astype(np.uint8)
        
        # Apply contrast enhancement for better visibility
        # Use percentile-based normalization to handle outliers
        p2, p98 = np.percentile(img_array, (2, 98))
        if p98 > p2:
            img_array = np.clip((img_array - p2) / (p98 - p2) * 255, 0, 255).astype(np.uint8)
        
        # Convert back to PIL Image and then to RGB
        image = Image.fromarray(img_array, mode='L')
        image = image.convert('RGB')
    else:
        # Already RGB or other format - ensure RGB
        image = image.convert('RGB')
    
    return image


def predict_single_image(image_path: str,
                        model_path: str = None,
                        conf_threshold: float = None,
                        iou_threshold: float = None,
                        imgsz: int = None,
                        save_output: bool = True,
                        output_dir: str = None):
    """
    Predict fractures on a single image
    
    Args:
        image_path: Path to input image
        model_path: Path to model checkpoint
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        imgsz: Image size for inference
        save_output: Whether to save annotated output image
        output_dir: Directory to save output (uses DETECTION_LOG_DIR if None)
    
    Returns:
        Dictionary with detection results
    """
    if model_path is None:
        model_path = get_best_model_path()
    
    if conf_threshold is None:
        conf_threshold = YOLO_CONFIDENCE_THRESHOLD
    if iou_threshold is None:
        iou_threshold = YOLO_IOU_THRESHOLD
    if imgsz is None:
        imgsz = YOLO_IMAGE_SIZE
    if output_dir is None:
        output_dir = DETECTION_LOG_DIR
    
    # Check if image exists
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Load model
    print(f"Loading model from {model_path}...")
    model = load_detection_checkpoint(model_path)
    model.conf = conf_threshold
    model.iou = iou_threshold
    
    # Load image - handle X-ray images properly
    print(f"Processing image: {image_path}")
    image = load_xray_image(image_path)
    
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
    
    # Print results
    print("\n" + "=" * 70)
    print("Detection Results")
    print("=" * 70)
    print(f"Image: {image_path}")
    print(f"Number of detections: {len(detections)}")
    
    if len(detections) > 0:
        print("\nDetections:")
        for i, det in enumerate(detections):
            print(f"  Detection {i+1}:")
            print(f"    Bounding box: {det['bbox']}")
            print(f"    Confidence: {det['confidence']:.4f}")
            print(f"    Class: {det['class_name']}")
    else:
        print("\nNo fractures detected.")
    
    print("=" * 70)
    
    # Draw bounding boxes on image
    if len(detections) > 0:
        boxes = [det['bbox'] for det in detections]
        confidences = [det['confidence'] for det in detections]
        labels = [det['class_name'] for det in detections]
        
        annotated_image = draw_bounding_boxes_pil(image, boxes, confidences, labels)
        
        # Save output
        if save_output:
            os.makedirs(output_dir, exist_ok=True)
            output_filename = f"detected_{os.path.basename(image_path)}"
            output_path = os.path.join(output_dir, output_filename)
            annotated_image.save(output_path)
            print(f"\nAnnotated image saved to: {output_path}")
    else:
        annotated_image = image
    
    return {
        'image_path': image_path,
        'detections': detections,
        'num_detections': len(detections),
        'has_fracture': len(detections) > 0,
        'annotated_image': annotated_image
    }


def predict_batch(image_paths: list,
                 model_path: str = None,
                 conf_threshold: float = None,
                 iou_threshold: float = None,
                 imgsz: int = None,
                 save_output: bool = True,
                 output_dir: str = None,
                 save_grid: bool = True):
    """
    Predict fractures on multiple images
    
    Args:
        image_paths: List of image paths
        model_path: Path to model checkpoint
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        imgsz: Image size for inference
        save_output: Whether to save individual annotated images
        output_dir: Directory to save outputs
        save_grid: Whether to save grid visualization
    
    Returns:
        List of detection results
    """
    if model_path is None:
        model_path = get_best_model_path()
    
    if conf_threshold is None:
        conf_threshold = YOLO_CONFIDENCE_THRESHOLD
    if iou_threshold is None:
        iou_threshold = YOLO_IOU_THRESHOLD
    if imgsz is None:
        imgsz = YOLO_IMAGE_SIZE
    if output_dir is None:
        output_dir = DETECTION_LOG_DIR
    
    # Load model once
    print(f"Loading model from {model_path}...")
    model = load_detection_checkpoint(model_path)
    model.conf = conf_threshold
    model.iou = iou_threshold
    
    all_results = []
    all_images = []
    all_detections = []
    
    # Process each image
    for idx, image_path in enumerate(image_paths):
        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}, skipping...")
            continue
        
        print(f"Processing {idx+1}/{len(image_paths)}: {image_path}")
        
        # Load image - handle X-ray images properly
        image = load_xray_image(image_path)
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
        
        # Draw bounding boxes
        if len(detections) > 0:
            boxes = [det['bbox'] for det in detections]
            confidences = [det['confidence'] for det in detections]
            labels = [det['class_name'] for det in detections]
            annotated_image = draw_bounding_boxes_pil(image, boxes, confidences, labels)
            
            if save_output:
                os.makedirs(output_dir, exist_ok=True)
                output_filename = f"detected_{os.path.basename(image_path)}"
                output_path = os.path.join(output_dir, output_filename)
                annotated_image.save(output_path)
        else:
            annotated_image = image
        
        all_results.append({
            'image_path': image_path,
            'detections': detections,
            'num_detections': len(detections),
            'has_fracture': len(detections) > 0
        })
        
        all_images.append(image_np)
        all_detections.append(detections)
    
    # Save grid visualization
    if save_grid and len(all_images) > 0:
        os.makedirs(output_dir, exist_ok=True)
        grid_path = os.path.join(output_dir, "batch_detections_grid.png")
        visualize_detections_grid(
            all_images,
            all_detections,
            save_path=grid_path,
            num_cols=4
        )
        print(f"\nGrid visualization saved to: {grid_path}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("Batch Inference Summary")
    print("=" * 70)
    print(f"Total images processed: {len(all_results)}")
    print(f"Images with fractures: {sum(1 for r in all_results if r['has_fracture'])}")
    print(f"Total detections: {sum(r['num_detections'] for r in all_results)}")
    print("=" * 70)
    
    return all_results


def predict_directory(directory_path: str,
                     model_path: str = None,
                     conf_threshold: float = None,
                     iou_threshold: float = None,
                     imgsz: int = None,
                     extensions: tuple = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'),
                     **kwargs):
    """
    Predict fractures on all images in a directory
    
    Args:
        directory_path: Path to directory containing images
        model_path: Path to model checkpoint
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold
        imgsz: Image size
        extensions: Image file extensions to process
        **kwargs: Additional arguments passed to predict_batch
    
    Returns:
        List of detection results
    """
    # Find all images in directory
    image_paths = []
    for ext in extensions:
        image_paths.extend(Path(directory_path).glob(f"*{ext}"))
        image_paths.extend(Path(directory_path).glob(f"**/*{ext}"))
    
    image_paths = [str(p) for p in image_paths]
    
    if len(image_paths) == 0:
        print(f"No images found in {directory_path}")
        return []
    
    print(f"Found {len(image_paths)} images in {directory_path}")
    
    return predict_batch(
        image_paths,
        model_path=model_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        imgsz=imgsz,
        **kwargs
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Fracture detection inference')
    parser.add_argument('input', type=str, help='Input image path, directory, or comma-separated list of images')
    parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint')
    parser.add_argument('--conf', type=float, default=None, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=None, help='IoU threshold')
    parser.add_argument('--imgsz', type=int, default=None, help='Image size')
    parser.add_argument('--output-dir', type=str, default=None, help='Output directory')
    parser.add_argument('--no-save', action='store_true', help='Do not save output images')
    parser.add_argument('--no-grid', action='store_true', help='Do not save grid visualization')
    
    args = parser.parse_args()
    
    # Determine input type
    if os.path.isfile(args.input):
        # Single image
        predict_single_image(
            args.input,
            model_path=args.model,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz,
            save_output=not args.no_save,
            output_dir=args.output_dir
        )
    elif os.path.isdir(args.input):
        # Directory
        predict_directory(
            args.input,
            model_path=args.model,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz,
            save_output=not args.no_save,
            output_dir=args.output_dir,
            save_grid=not args.no_grid
        )
    else:
        # Comma-separated list
        image_paths = [p.strip() for p in args.input.split(',')]
        predict_batch(
            image_paths,
            model_path=args.model,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz,
            save_output=not args.no_save,
            output_dir=args.output_dir,
            save_grid=not args.no_grid
        )

