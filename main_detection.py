"""
Main entry point for wrist fracture detection system
Unified interface for training, evaluation, and inference
"""
import argparse
import os
import sys
from pathlib import Path

# Import detection modules
from train_detection import train_yolo_model
from evaluate_detection import evaluate_model
from infer_detection import predict_single_image, predict_batch, predict_directory
from config import (
    DETECTION_CHECKPOINT_DIR,
    DETECTION_BEST_MODEL_NAME,
    ANNOTATIONS_CSV_TRAIN,
    ANNOTATIONS_CSV_VALID
)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Wrist Fracture Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train model
  python main_detection.py train
  
  # Evaluate model
  python main_detection.py evaluate
  
  # Predict on single image
  python main_detection.py predict image.png
  
  # Predict on directory
  python main_detection.py predict /path/to/images/
  
  # Predict on multiple images
  python main_detection.py predict img1.png,img2.png,img3.png
        """
    )
    
    subparsers = parser.add_subparsers(dest='mode', help='Operation mode')
    
    # Training mode
    train_parser = subparsers.add_parser('train', help='Train detection model')
    train_parser.add_argument('--data', type=str, default=None, help='Path to YOLO data YAML file')
    train_parser.add_argument('--model', type=str, default=None, help='YOLO model size (yolov8n/s/m/l/x)')
    train_parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    train_parser.add_argument('--batch', type=int, default=None, help='Batch size')
    train_parser.add_argument('--imgsz', type=int, default=None, help='Image size')
    train_parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    train_parser.add_argument('--patience', type=int, default=None, help='Early stopping patience')
    train_parser.add_argument('--project', type=str, default=None, help='Project directory')
    train_parser.add_argument('--name', type=str, default=None, help='Experiment name')
    
    # Evaluation mode
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate detection model')
    eval_parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint')
    eval_parser.add_argument('--annotations', type=str, default=None, help='Path to validation annotations CSV')
    eval_parser.add_argument('--conf', type=float, default=None, help='Confidence threshold')
    eval_parser.add_argument('--iou', type=float, default=None, help='IoU threshold')
    eval_parser.add_argument('--imgsz', type=int, default=None, help='Image size')
    eval_parser.add_argument('--samples', type=int, default=50, help='Number of sample images to visualize')
    eval_parser.add_argument('--no-viz', action='store_true', help='Skip visualization generation')
    
    # Inference mode
    predict_parser = subparsers.add_parser('predict', help='Run inference on images')
    predict_parser.add_argument('input', type=str, help='Input image path, directory, or comma-separated list')
    predict_parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint')
    predict_parser.add_argument('--conf', type=float, default=None, help='Confidence threshold')
    predict_parser.add_argument('--iou', type=float, default=None, help='IoU threshold')
    predict_parser.add_argument('--imgsz', type=int, default=None, help='Image size')
    predict_parser.add_argument('--output-dir', type=str, default=None, help='Output directory')
    predict_parser.add_argument('--no-save', action='store_true', help='Do not save output images')
    predict_parser.add_argument('--no-grid', action='store_true', help='Do not save grid visualization')
    
    args = parser.parse_args()
    
    if args.mode is None:
        parser.print_help()
        sys.exit(1)
    
    # Execute based on mode
    if args.mode == 'train':
        print("=" * 70)
        print("Wrist Fracture Detection - Training Mode")
        print("=" * 70)
        
        # Check if annotation files exist
        if not os.path.exists(ANNOTATIONS_CSV_TRAIN):
            print(f"Warning: Training annotations not found: {ANNOTATIONS_CSV_TRAIN}")
            print("Please update ANNOTATIONS_CSV_TRAIN in config.py or provide --data argument")
        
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
    
    elif args.mode == 'evaluate':
        print("=" * 70)
        print("Wrist Fracture Detection - Evaluation Mode")
        print("=" * 70)
        
        # Check if model exists
        model_path = args.model
        if model_path is None:
            model_path = os.path.join(DETECTION_CHECKPOINT_DIR, DETECTION_BEST_MODEL_NAME)
        
        if not os.path.exists(model_path):
            print(f"Error: Model not found: {model_path}")
            print("Please train a model first or provide --model argument")
            sys.exit(1)
        
        # Check if validation annotations exist
        annotations_csv = args.annotations
        if annotations_csv is None:
            annotations_csv = ANNOTATIONS_CSV_VALID
        
        if not os.path.exists(annotations_csv):
            print(f"Warning: Validation annotations not found: {annotations_csv}")
            print("Evaluation will use YOLO's built-in validation if data YAML exists")
        
        evaluate_model(
            model_path=model_path,
            annotations_csv=annotations_csv,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz,
            num_samples=args.samples,
            save_visualizations=not args.no_viz
        )
    
    elif args.mode == 'predict':
        print("=" * 70)
        print("Wrist Fracture Detection - Inference Mode")
        print("=" * 70)
        
        # Check if model exists
        model_path = args.model
        if model_path is None:
            model_path = os.path.join(DETECTION_CHECKPOINT_DIR, DETECTION_BEST_MODEL_NAME)
        
        if not os.path.exists(model_path):
            print(f"Error: Model not found: {model_path}")
            print("Please train a model first or provide --model argument")
            sys.exit(1)
        
        # Determine input type
        input_path = args.input
        
        if os.path.isfile(input_path):
            # Single image
            print(f"Processing single image: {input_path}")
            result = predict_single_image(
                input_path,
                model_path=model_path,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                imgsz=args.imgsz,
                save_output=not args.no_save,
                output_dir=args.output_dir
            )
            print(f"\nResult: {'Fracture detected' if result['has_fracture'] else 'No fracture detected'}")
            print(f"Number of detections: {result['num_detections']}")
        
        elif os.path.isdir(input_path):
            # Directory
            print(f"Processing directory: {input_path}")
            results = predict_directory(
                input_path,
                model_path=model_path,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                imgsz=args.imgsz,
                save_output=not args.no_save,
                output_dir=args.output_dir,
                save_grid=not args.no_grid
            )
            print(f"\nProcessed {len(results)} images")
            print(f"Images with fractures: {sum(1 for r in results if r['has_fracture'])}")
        
        else:
            # Comma-separated list
            image_paths = [p.strip() for p in input_path.split(',')]
            print(f"Processing {len(image_paths)} images")
            results = predict_batch(
                image_paths,
                model_path=model_path,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                imgsz=args.imgsz,
                save_output=not args.no_save,
                output_dir=args.output_dir,
                save_grid=not args.no_grid
            )
            print(f"\nProcessed {len(results)} images")
            print(f"Images with fractures: {sum(1 for r in results if r['has_fracture'])}")
    
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

