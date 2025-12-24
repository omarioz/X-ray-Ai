"""
Model inference wrapper for the web app
Manages both classification and detection models
"""
import torch
from PIL import Image
import os
from pathlib import Path
from typing import List, Dict, Optional

# Import existing modules
from model import get_model
from detection_model import load_detection_checkpoint, get_best_model_path
from config import (
    MODEL_NAME, NUM_CLASSES, PRETRAINED, DEVICE,
    CHECKPOINT_DIR, BEST_MODEL_NAME,
    YOLO_CONFIDENCE_THRESHOLD, YOLO_IOU_THRESHOLD, YOLO_IMAGE_SIZE
)
from transforms import get_val_transforms
from utils import load_checkpoint
from detection_utils import format_detection_results


class ModelManager:
    """Manages both classification and detection models with lazy loading"""
    
    def __init__(self):
        self.classification_model = None
        self.detection_model = None
        self.device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
        self.classification_loaded = False
        self.detection_loaded = False
        self.classification_model_path = None
        self.detection_model_path = None
    
    def load_classification_model(self, model_path: Optional[str] = None):
        """Load the normal/abnormal classification model"""
        if self.classification_loaded and model_path == self.classification_model_path:
            return
        
        if model_path is None:
            model_path = os.path.join(CHECKPOINT_DIR, BEST_MODEL_NAME)
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Classification model not found: {model_path}")
        
        print(f"Loading classification model from {model_path}...")
        self.classification_model = get_model(MODEL_NAME, NUM_CLASSES, PRETRAINED)
        self.classification_model = self.classification_model.to(self.device)
        load_checkpoint(model_path, self.classification_model)
        self.classification_model.eval()
        self.classification_loaded = True
        self.classification_model_path = model_path
        print("Classification model loaded!")
    
    def load_detection_model(self, model_path: Optional[str] = None):
        """Load the fracture detection model"""
        if self.detection_loaded and model_path == self.detection_model_path:
            return
        
        if model_path is None:
            model_path = get_best_model_path()
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Detection model not found: {model_path}")
        
        print(f"Loading detection model from {model_path}...")
        self.detection_model = load_detection_checkpoint(model_path)
        self.detection_loaded = True
        self.detection_model_path = model_path
        print("Detection model loaded!")
    
    def classify_image(self, image_path: str) -> Dict:
        """
        Classify image as normal or abnormal
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with prediction, confidence, and probabilities
        """
        if not self.classification_loaded:
            self.load_classification_model()
        
        # Load and preprocess image
        transform = get_val_transforms()
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.classification_model(image_tensor)
            proba = torch.softmax(output, dim=1)
            pred_class = torch.argmax(proba, dim=1).item()
            confidence = proba[0][pred_class].item()
        
        return {
            'prediction': 'Normal' if pred_class == 0 else 'Abnormal',
            'confidence': float(confidence),
            'normal_prob': float(proba[0][0].item()),
            'abnormal_prob': float(proba[0][1].item()),
            'pred_class': int(pred_class)
        }
    
    def detect_fractures(self, image_path: str, conf_threshold: Optional[float] = None) -> Dict:
        """
        Detect fractures in image
        
        Args:
            image_path: Path to the image file
            conf_threshold: Confidence threshold for detection
            
        Returns:
            Dictionary with detection results
        """
        if not self.detection_loaded:
            self.load_detection_model()
        
        if conf_threshold is None:
            conf_threshold = YOLO_CONFIDENCE_THRESHOLD
        
        # Check if image exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Use pre-loaded model
        self.detection_model.conf = conf_threshold
        self.detection_model.iou = YOLO_IOU_THRESHOLD
        
        # Load image - handle X-ray images properly (from infer_detection)
        from infer_detection import load_xray_image
        image = load_xray_image(image_path)
        
        # Run inference
        results = self.detection_model.predict(
            image_path,
            imgsz=YOLO_IMAGE_SIZE,
            conf=conf_threshold,
            iou=YOLO_IOU_THRESHOLD,
            verbose=False
        )
        
        # Format results
        detections = format_detection_results(results[0], conf_threshold)
        
        # Draw bounding boxes on image
        from detection_utils import draw_bounding_boxes_pil
        if len(detections) > 0:
            boxes = [det['bbox'] for det in detections]
            confidences = [det['confidence'] for det in detections]
            labels = [det['class_name'] for det in detections]
            annotated_image = draw_bounding_boxes_pil(image, boxes, confidences, labels)
        else:
            annotated_image = image
        
        return {
            'image_path': image_path,
            'detections': detections,
            'num_detections': len(detections),
            'has_fracture': len(detections) > 0,
            'annotated_image': annotated_image
        }
    
    def process_batch(self, image_paths: List[str], 
                     analysis_mode: str = "both",
                     conf_threshold: Optional[float] = None) -> List[Dict]:
        """
        Process multiple images efficiently
        
        Args:
            image_paths: List of image paths
            analysis_mode: "both", "classification", or "detection"
            conf_threshold: Confidence threshold for detection
            
        Returns:
            List of result dictionaries
        """
        results = []
        
        # Pre-load models if needed
        if analysis_mode in ["both", "classification"]:
            if not self.classification_loaded:
                self.load_classification_model()
        
        if analysis_mode in ["both", "detection"]:
            if not self.detection_loaded:
                self.load_detection_model()
        
        for image_path in image_paths:
            if not os.path.exists(image_path):
                results.append({
                    'image_path': image_path,
                    'error': 'File not found',
                    'success': False
                })
                continue
            
            result = {
                'image_path': image_path,
                'image_name': os.path.basename(image_path),
                'success': True
            }
            
            try:
                # Classification
                if analysis_mode in ["both", "classification"]:
                    classification_result = self.classify_image(image_path)
                    result.update({
                        'classification': classification_result,
                        'prediction': classification_result['prediction'],
                        'confidence': classification_result['confidence']
                    })
                
                # Detection
                if analysis_mode in ["both", "detection"]:
                    detection_result = self.detect_fractures(image_path, conf_threshold)
                    result.update({
                        'detection': detection_result,
                        'has_fracture': detection_result['has_fracture'],
                        'num_detections': detection_result['num_detections'],
                        'detections': detection_result['detections']
                    })
                
            except Exception as e:
                result['error'] = str(e)
                result['success'] = False
            
            results.append(result)
        
        return results


# Global model manager instance (singleton pattern)
_model_manager = None

def get_model_manager() -> ModelManager:
    """Get the global model manager instance"""
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager

