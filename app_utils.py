"""
Utility functions for the Streamlit app
"""
import pandas as pd
import numpy as np
from PIL import Image
from typing import List, Dict, Optional, Tuple
import os
from pathlib import Path


def format_results_table(results: List[Dict]) -> pd.DataFrame:
    """
    Convert results to pandas DataFrame for display
    
    Args:
        results: List of result dictionaries from batch processing
    
    Returns:
        DataFrame with formatted results
    """
    rows = []
    
    for result in results:
        if not result.get('success', False):
            rows.append({
                'Image Name': result.get('image_name', 'Unknown'),
                'Status': 'Error',
                'Prediction': '-',
                'Confidence': '-',
                'Fractures': '-',
                'Error': result.get('error', 'Unknown error')
            })
            continue
        
        row = {
            'Image Name': result.get('image_name', 'Unknown'),
            'Status': 'Success'
        }
        
        # Classification data
        if 'classification' in result:
            cls = result['classification']
            row['Prediction'] = cls.get('prediction', '-')
            row['Confidence'] = f"{cls.get('confidence', 0):.2%}"
        else:
            row['Prediction'] = '-'
            row['Confidence'] = '-'
        
        # Detection data
        if 'detection' in result:
            det = result['detection']
            row['Fractures'] = 'Yes' if det.get('has_fracture', False) else 'No'
            row['Num Detections'] = det.get('num_detections', 0)
        else:
            row['Fractures'] = '-'
            row['Num Detections'] = '-'
        
        rows.append(row)
    
    return pd.DataFrame(rows)


def create_comparison_grid(images: List[Image.Image], 
                          results: List[Dict],
                          num_cols: int = 2) -> Image.Image:
    """
    Generate side-by-side visualization of multiple images
    
    Args:
        images: List of PIL Images
        results: List of result dictionaries
        num_cols: Number of columns in grid
    
    Returns:
        Combined PIL Image
    """
    from PIL import ImageDraw, ImageFont
    
    num_images = len(images)
    num_rows = (num_images + num_cols - 1) // num_cols
    
    # Get max dimensions
    max_width = max(img.width for img in images)
    max_height = max(img.height for img in images)
    
    # Create grid image
    grid_width = max_width * num_cols
    grid_height = max_height * num_rows
    grid_image = Image.new('RGB', (grid_width, grid_height), color='white')
    
    # Try to load font
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        except:
            font = ImageFont.load_default()
    
    for idx, (img, result) in enumerate(zip(images, results)):
        row = idx // num_cols
        col = idx % num_cols
        
        x_offset = col * max_width
        y_offset = row * max_height
        
        # Resize image to fit
        img_resized = img.resize((max_width, max_height), Image.Resampling.LANCZOS)
        
        # Paste image
        grid_image.paste(img_resized, (x_offset, y_offset))
        
        # Add text overlay
        draw = ImageDraw.Draw(grid_image)
        
        # Get result text
        text_lines = [f"Image: {result.get('image_name', 'Unknown')}"]
        
        if 'classification' in result:
            cls = result['classification']
            text_lines.append(f"Prediction: {cls.get('prediction', '-')}")
            text_lines.append(f"Confidence: {cls.get('confidence', 0):.2%}")
        
        if 'detection' in result:
            det = result['detection']
            text_lines.append(f"Fractures: {'Yes' if det.get('has_fracture') else 'No'}")
            if det.get('has_fracture'):
                text_lines.append(f"Count: {det.get('num_detections', 0)}")
        
        # Draw text background
        text = "\n".join(text_lines)
        bbox = draw.textbbox((x_offset + 10, y_offset + 10), text, font=font)
        draw.rectangle(bbox, fill=(0, 0, 0, 180))
        draw.text((x_offset + 10, y_offset + 10), text, fill=(255, 255, 255), font=font)
    
    return grid_image


def export_to_csv(data: List[Dict], filename: str) -> str:
    """
    Export data to CSV file
    
    Args:
        data: List of dictionaries to export
        filename: Output filename
    
    Returns:
        Path to exported file
    """
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
    return filename


def export_to_json(data: List[Dict], filename: str) -> str:
    """
    Export data to JSON file
    
    Args:
        data: List of dictionaries to export
        filename: Output filename
    
    Returns:
        Path to exported file
    """
    import json
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)
    return filename


def validate_image(image: Image.Image, max_size_mb: float = 10.0) -> Tuple[bool, Optional[str]]:
    """
    Check image format and size
    
    Args:
        image: PIL Image
        max_size_mb: Maximum size in MB (for file size check)
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check format
    if image.format not in ['PNG', 'JPEG', 'JPG']:
        return False, f"Unsupported format: {image.format}. Use PNG or JPEG."
    
    # Check dimensions
    width, height = image.size
    if width < 64 or height < 64:
        return False, "Image too small. Minimum size: 64x64 pixels."
    
    if width > 4096 or height > 4096:
        return False, "Image too large. Maximum size: 4096x4096 pixels."
    
    return True, None


def preprocess_image(image: Image.Image) -> Image.Image:
    """
    Handle different image formats and normalize
    
    Args:
        image: PIL Image
    
    Returns:
        Preprocessed PIL Image
    """
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    return image


def save_uploaded_file(uploaded_file, save_dir: str = "temp_uploads") -> str:
    """
    Save uploaded file to disk
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        save_dir: Directory to save file
    
    Returns:
        Path to saved file
    """
    os.makedirs(save_dir, exist_ok=True)
    
    file_path = os.path.join(save_dir, uploaded_file.name)
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return file_path


def cleanup_temp_files(file_paths: List[str]):
    """
    Clean up temporary files
    
    Args:
        file_paths: List of file paths to delete
    """
    for file_path in file_paths:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception as e:
            print(f"Error deleting {file_path}: {e}")


def format_detection_summary(detections: List[Dict]) -> str:
    """
    Format detection results as a summary string
    
    Args:
        detections: List of detection dictionaries
    
    Returns:
        Formatted summary string
    """
    if not detections:
        return "No fractures detected"
    
    summary = f"Found {len(detections)} fracture(s):\n"
    for i, det in enumerate(detections, 1):
        bbox = det.get('bbox', [])
        conf = det.get('confidence', 0)
        summary += f"  {i}. Confidence: {conf:.2%}, Location: ({bbox[0]:.0f}, {bbox[1]:.0f}) to ({bbox[2]:.0f}, {bbox[3]:.0f})\n"
    
    return summary




