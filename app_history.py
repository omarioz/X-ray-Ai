"""
History management for analysis results
Uses Streamlit session state for storage
"""
import streamlit as st
from datetime import datetime
from typing import List, Dict, Optional
import json
import os


def initialize_history():
    """Initialize history in session state if not present"""
    if 'analysis_history' not in st.session_state:
        st.session_state['analysis_history'] = []


def save_result(image_path: str, results: Dict, timestamp: Optional[datetime] = None) -> Dict:
    """
    Save analysis results to history
    
    Args:
        image_path: Path to the analyzed image
        results: Dictionary containing analysis results
        timestamp: Optional timestamp (uses current time if None)
    
    Returns:
        Saved history entry
    """
    initialize_history()
    
    if timestamp is None:
        timestamp = datetime.now()
    
    history_entry = {
        'id': len(st.session_state['analysis_history']),
        'timestamp': timestamp.isoformat(),
        'image_path': image_path,
        'image_name': os.path.basename(image_path),
        'results': results
    }
    
    st.session_state['analysis_history'].append(history_entry)
    return history_entry


def load_history() -> List[Dict]:
    """
    Retrieve all previous analyses
    
    Returns:
        List of history entries
    """
    initialize_history()
    return st.session_state['analysis_history'].copy()


def clear_history():
    """Reset history"""
    if 'analysis_history' in st.session_state:
        st.session_state['analysis_history'] = []


def get_history_by_filter(
    result_type: Optional[str] = None,
    has_fracture: Optional[bool] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None
) -> List[Dict]:
    """
    Filter history by various criteria
    
    Args:
        result_type: "Normal" or "Abnormal" (from classification)
        has_fracture: True/False for fracture presence
        date_from: Start date filter
        date_to: End date filter
    
    Returns:
        Filtered list of history entries
    """
    history = load_history()
    filtered = []
    
    for entry in history:
        # Date filter
        if date_from or date_to:
            entry_time = datetime.fromisoformat(entry['timestamp'])
            if date_from and entry_time < date_from:
                continue
            if date_to and entry_time > date_to:
                continue
        
        results = entry.get('results', {})
        
        # Classification filter
        if result_type:
            classification = results.get('classification', {})
            if classification.get('prediction') != result_type:
                continue
        
        # Fracture filter
        if has_fracture is not None:
            detection = results.get('detection', {})
            if detection.get('has_fracture') != has_fracture:
                continue
        
        filtered.append(entry)
    
    return filtered


def export_history(format: str = 'json', filepath: Optional[str] = None) -> str:
    """
    Export history to file
    
    Args:
        format: 'json' or 'csv'
        filepath: Optional file path (generates if None)
    
    Returns:
        Path to exported file
    """
    history = load_history()
    
    if format.lower() == 'json':
        if filepath is None:
            filepath = f"history_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filepath, 'w') as f:
            json.dump(history, f, indent=2)
        
        return filepath
    
    elif format.lower() == 'csv':
        import pandas as pd
        
        if filepath is None:
            filepath = f"history_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        # Flatten history for CSV
        rows = []
        for entry in history:
            row = {
                'id': entry['id'],
                'timestamp': entry['timestamp'],
                'image_name': entry['image_name'],
                'image_path': entry['image_path']
            }
            
            results = entry.get('results', {})
            
            # Classification data
            if 'classification' in results:
                cls = results['classification']
                row['prediction'] = cls.get('prediction', '')
                row['confidence'] = cls.get('confidence', 0)
                row['normal_prob'] = cls.get('normal_prob', 0)
                row['abnormal_prob'] = cls.get('abnormal_prob', 0)
            
            # Detection data
            if 'detection' in results:
                det = results['detection']
                row['has_fracture'] = det.get('has_fracture', False)
                row['num_detections'] = det.get('num_detections', 0)
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False)
        
        return filepath
    
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'json' or 'csv'")


def get_statistics() -> Dict:
    """
    Calculate statistics from history
    
    Returns:
        Dictionary with statistics
    """
    history = load_history()
    
    if len(history) == 0:
        return {
            'total_analyses': 0,
            'normal_count': 0,
            'abnormal_count': 0,
            'fracture_count': 0,
            'no_fracture_count': 0,
            'avg_confidence': 0,
            'avg_detection_confidence': 0
        }
    
    normal_count = 0
    abnormal_count = 0
    fracture_count = 0
    no_fracture_count = 0
    confidences = []
    detection_confidences = []
    
    for entry in history:
        results = entry.get('results', {})
        
        # Classification stats
        if 'classification' in results:
            cls = results['classification']
            if cls.get('prediction') == 'Normal':
                normal_count += 1
            else:
                abnormal_count += 1
            confidences.append(cls.get('confidence', 0))
        
        # Detection stats
        if 'detection' in results:
            det = results['detection']
            if det.get('has_fracture'):
                fracture_count += 1
                # Average confidence of detections
                detections = det.get('detections', [])
                if detections:
                    avg_det_conf = sum(d['confidence'] for d in detections) / len(detections)
                    detection_confidences.append(avg_det_conf)
            else:
                no_fracture_count += 1
    
    return {
        'total_analyses': len(history),
        'normal_count': normal_count,
        'abnormal_count': abnormal_count,
        'fracture_count': fracture_count,
        'no_fracture_count': no_fracture_count,
        'avg_confidence': sum(confidences) / len(confidences) if confidences else 0,
        'avg_detection_confidence': sum(detection_confidences) / len(detection_confidences) if detection_confidences else 0,
        'normal_percentage': (normal_count / len(history) * 100) if history else 0,
        'abnormal_percentage': (abnormal_count / len(history) * 100) if history else 0,
        'fracture_percentage': (fracture_count / len(history) * 100) if history else 0
    }




