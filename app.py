"""
Streamlit web application for wrist X-ray AI analysis
Multi-page app with single image analysis, batch processing, history, and settings
"""
import streamlit as st
from PIL import Image
import os
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Import app modules
from app_models import get_model_manager
from app_history import (
    initialize_history, save_result, load_history, clear_history,
    get_history_by_filter, export_history, get_statistics
)
from app_utils import (
    format_results_table, create_comparison_grid, export_to_csv,
    validate_image, preprocess_image, save_uploaded_file, cleanup_temp_files,
    format_detection_summary
)
from config import YOLO_CONFIDENCE_THRESHOLD

# Page configuration
st.set_page_config(
    page_title="Wrist X-ray AI Analysis",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'model_manager' not in st.session_state:
    st.session_state.model_manager = get_model_manager()

initialize_history()

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .result-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
    }
</style>
""", unsafe_allow_html=True)


def page_single_image():
    """Single Image Analysis Page"""
    st.title("📤 Single Image Analysis")
    st.markdown("Upload a wrist X-ray image to analyze with AI models")
    
    # Sidebar settings
    st.sidebar.header("⚙️ Analysis Settings")
    
    analysis_mode = st.sidebar.radio(
        "Analysis Mode",
        ["Both Models", "Classification Only", "Detection Only"],
        help="Choose which models to run"
    )
    
    conf_threshold = None
    if analysis_mode in ["Both Models", "Detection Only"]:
        conf_threshold = st.sidebar.slider(
            "Detection Confidence Threshold",
            min_value=0.1,
            max_value=1.0,
            value=YOLO_CONFIDENCE_THRESHOLD,
            step=0.05,
            help="Higher values = more confident detections only"
        )
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a wrist X-ray image",
        type=['png', 'jpg', 'jpeg'],
        help="Upload a wrist X-ray image in PNG, JPG, or JPEG format"
    )
    
    if uploaded_file is not None:
        # Save uploaded file
        temp_path = save_uploaded_file(uploaded_file)
        
        try:
            # Load and validate image
            image = Image.open(uploaded_file)
            image = preprocess_image(image)
            is_valid, error_msg = validate_image(image)
            
            if not is_valid:
                st.error(f"Invalid image: {error_msg}")
                cleanup_temp_files([temp_path])
                return
            
            # Display original image
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📷 Original Image")
                st.image(image, use_container_width=True)
            
            with col2:
                st.subheader("🔍 Analysis Results")
                
                results = {}
                
                # Run classification
                if analysis_mode in ["Both Models", "Classification Only"]:
                    with st.spinner("Running classification model..."):
                        try:
                            classification_result = st.session_state.model_manager.classify_image(temp_path)
                            results['classification'] = classification_result
                            
                            pred = classification_result['prediction']
                            conf = classification_result['confidence']
                            
                            st.markdown("### Classification Result")
                            if pred == "Normal":
                                st.success(f"✅ **{pred}** (Confidence: {conf:.2%})")
                            else:
                                st.error(f"⚠️ **{pred}** (Confidence: {conf:.2%})")
                            
                            st.progress(conf)
                            st.caption(f"Normal: {classification_result['normal_prob']:.2%} | "
                                      f"Abnormal: {classification_result['abnormal_prob']:.2%}")
                            
                            if analysis_mode == "Both Models":
                                st.divider()
                        except Exception as e:
                            st.error(f"Classification error: {str(e)}")
                            results['classification_error'] = str(e)
                
                # Run detection
                if analysis_mode in ["Both Models", "Detection Only"]:
                    with st.spinner("Detecting fractures..."):
                        try:
                            detection_result = st.session_state.model_manager.detect_fractures(
                                temp_path, conf_threshold
                            )
                            results['detection'] = detection_result
                            
                            st.markdown("### Fracture Detection Result")
                            if detection_result['has_fracture']:
                                st.error(f"🚨 **Fracture Detected!**")
                                st.write(f"Number of fractures: **{detection_result['num_detections']}**")
                                
                                # Show detection details
                                with st.expander("View Detection Details"):
                                    for i, det in enumerate(detection_result['detections']):
                                        st.write(f"**Fracture {i+1}:**")
                                        st.write(f"- Confidence: {det['confidence']:.2%}")
                                        st.write(f"- Location: {det['bbox']}")
                                
                                # Display annotated image
                                annotated_img = detection_result['annotated_image']
                                st.image(annotated_img, caption="Detected Fractures", use_container_width=True)
                            else:
                                st.success("✅ **No fractures detected**")
                        except Exception as e:
                            st.error(f"Detection error: {str(e)}")
                            results['detection_error'] = str(e)
                
                # Save to history button
                if st.button("💾 Save to History", type="primary"):
                    save_result(temp_path, results)
                    st.success("Results saved to history!")
                    st.rerun()
            
            # Clean up temp file after a delay (or keep for history)
            # cleanup_temp_files([temp_path])  # Commented out to keep for history
            
        except Exception as e:
            st.error(f"Error processing image: {str(e)}")
            cleanup_temp_files([temp_path])
    else:
        st.info("👆 Please upload a wrist X-ray image to begin analysis")


def page_batch_processing():
    """Batch Processing Page"""
    st.title("📦 Batch Processing")
    st.markdown("Process multiple images at once")
    
    # Sidebar settings
    st.sidebar.header("⚙️ Batch Settings")
    
    analysis_mode = st.sidebar.radio(
        "Analysis Mode",
        ["Both Models", "Classification Only", "Detection Only"]
    )
    
    conf_threshold = None
    if analysis_mode in ["Both Models", "Detection Only"]:
        conf_threshold = st.sidebar.slider(
            "Detection Confidence Threshold",
            min_value=0.1,
            max_value=1.0,
            value=YOLO_CONFIDENCE_THRESHOLD,
            step=0.05
        )
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Choose multiple wrist X-ray images",
        type=['png', 'jpg', 'jpeg'],
        accept_multiple_files=True,
        help="Upload multiple images for batch processing"
    )
    
    if uploaded_files:
        if st.button("🚀 Process All Images", type="primary"):
            # Save uploaded files
            temp_paths = []
            for uploaded_file in uploaded_files:
                temp_path = save_uploaded_file(uploaded_file)
                temp_paths.append(temp_path)
            
            # Process images
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            model_manager = st.session_state.model_manager
            
            for idx, temp_path in enumerate(temp_paths):
                status_text.text(f"Processing {idx + 1}/{len(temp_paths)}: {os.path.basename(temp_path)}")
                progress_bar.progress((idx + 1) / len(temp_paths))
                
                try:
                    image_paths = [temp_path]
                    mode = "both" if analysis_mode == "Both Models" else analysis_mode.lower().replace(" only", "")
                    batch_results = model_manager.process_batch(
                        image_paths, 
                        analysis_mode=mode,
                        conf_threshold=conf_threshold
                    )
                    results.extend(batch_results)
                except Exception as e:
                    results.append({
                        'image_path': temp_path,
                        'image_name': os.path.basename(temp_path),
                        'error': str(e),
                        'success': False
                    })
            
            progress_bar.empty()
            status_text.empty()
            
            # Display results
            st.success(f"✅ Processed {len(results)} images")
            
            # Results table
            st.subheader("📊 Results Table")
            df = format_results_table(results)
            st.dataframe(df, use_container_width=True)
            
            # Grid view
            st.subheader("🖼️ Results Grid")
            with st.expander("View Image Grid"):
                # Load images and create grid
                images = []
                valid_results = []
                for result in results:
                    if result.get('success') and os.path.exists(result['image_path']):
                        try:
                            img = Image.open(result['image_path'])
                            images.append(img)
                            valid_results.append(result)
                        except:
                            pass
                
                if images:
                    grid_image = create_comparison_grid(images, valid_results, num_cols=3)
                    st.image(grid_image, use_container_width=True)
            
            # Export button
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📥 Export to CSV"):
                    filename = f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    export_to_csv(results, filename)
                    st.success(f"Exported to {filename}")
                    with open(filename, 'rb') as f:
                        st.download_button("Download CSV", f, filename, "text/csv")
            
            with col2:
                if st.button("💾 Save All to History"):
                    for result in results:
                        if result.get('success'):
                            # Structure results properly for history
                            history_results = {}
                            if 'classification' in result:
                                history_results['classification'] = result['classification']
                            if 'detection' in result:
                                history_results['detection'] = result['detection']
                            save_result(result['image_path'], history_results)
                    st.success("All results saved to history!")
                    st.rerun()
            
            # Cleanup
            # cleanup_temp_files(temp_paths)  # Keep for now


def page_history():
    """History & Comparison Page"""
    st.title("📚 Analysis History")
    st.markdown("View and compare previous analyses")
    
    history = load_history()
    
    if len(history) == 0:
        st.info("No analysis history yet. Run some analyses first!")
        return
    
    # Statistics dashboard
    st.subheader("📊 Statistics Dashboard")
    stats = get_statistics()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Analyses", stats['total_analyses'])
    with col2:
        st.metric("Normal", stats['normal_count'], f"{stats['normal_percentage']:.1f}%")
    with col3:
        st.metric("Abnormal", stats['abnormal_count'], f"{stats['abnormal_percentage']:.1f}%")
    with col4:
        st.metric("Fractures Detected", stats['fracture_count'], f"{stats['fracture_percentage']:.1f}%")
    
    # Charts
    col1, col2 = st.columns(2)
    with col1:
        # Classification distribution
        if stats['normal_count'] > 0 or stats['abnormal_count'] > 0:
            fig = px.pie(
                values=[stats['normal_count'], stats['abnormal_count']],
                names=['Normal', 'Abnormal'],
                title="Classification Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Fracture detection rate
        if stats['fracture_count'] > 0 or stats['no_fracture_count'] > 0:
            fig = px.pie(
                values=[stats['fracture_count'], stats['no_fracture_count']],
                names=['Fractures', 'No Fractures'],
                title="Fracture Detection Rate"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Filters
    st.subheader("🔍 Filters")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        filter_type = st.selectbox("Result Type", ["All", "Normal", "Abnormal"])
    with col2:
        filter_fracture = st.selectbox("Fracture Status", ["All", "Has Fracture", "No Fracture"])
    with col3:
        filter_date = st.date_input("Date Filter", value=None)
    
    # Apply filters
    filtered_history = history
    if filter_type != "All":
        filtered_history = get_history_by_filter(result_type=filter_type)
    if filter_fracture != "All":
        has_fracture = filter_fracture == "Has Fracture"
        filtered_history = [h for h in filtered_history 
                          if h.get('results', {}).get('detection', {}).get('has_fracture') == has_fracture]
    
    st.write(f"Showing {len(filtered_history)} of {len(history)} analyses")
    
    # History list
    st.subheader("📋 Analysis History")
    
    for entry in reversed(filtered_history):  # Most recent first
        with st.expander(f"{entry['image_name']} - {entry['timestamp'][:19]}"):
            col1, col2 = st.columns([1, 2])
            
            with col1:
                if os.path.exists(entry['image_path']):
                    img = Image.open(entry['image_path'])
                    st.image(img, use_container_width=True)
            
            with col2:
                results = entry.get('results', {})
                
                # Classification
                if 'classification' in results:
                    cls = results['classification']
                    st.write(f"**Classification:** {cls.get('prediction')} ({cls.get('confidence'):.2%})")
                
                # Detection
                if 'detection' in results:
                    det = results['detection']
                    if det.get('has_fracture'):
                        st.write(f"**Fractures:** {det.get('num_detections')} detected")
                        if 'annotated_image' in det:
                            st.image(det['annotated_image'], caption="Annotated Image", use_container_width=True)
                    else:
                        st.write("**Fractures:** None detected")
    
    # Export history
    st.subheader("📥 Export History")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Export to CSV"):
            filename = export_history('csv')
            st.success(f"Exported to {filename}")
            with open(filename, 'rb') as f:
                st.download_button("Download CSV", f, filename, "text/csv")
    with col2:
        if st.button("Export to JSON"):
            filename = export_history('json')
            st.success(f"Exported to {filename}")
            with open(filename, 'rb') as f:
                st.download_button("Download JSON", f, filename, "application/json")


def page_settings():
    """Settings Page"""
    st.title("⚙️ Settings")
    
    st.subheader("Model Configuration")
    
    # Model paths
    col1, col2 = st.columns(2)
    with col1:
        st.text_input("Classification Model Path", 
                     value=os.path.join("checkpoints", "best_wrist_model.pth"),
                     disabled=True)
    with col2:
        st.text_input("Detection Model Path",
                     value=os.path.join("checkpoints_detection", "best_fracture_detection.pt"),
                     disabled=True)
    
    st.subheader("Default Settings")
    st.slider("Default Detection Confidence", 0.1, 1.0, YOLO_CONFIDENCE_THRESHOLD, 0.05)
    
    st.subheader("History Management")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear History", type="secondary"):
            clear_history()
            st.success("History cleared!")
            st.rerun()
    
    with col2:
        history = load_history()
        st.write(f"Current history entries: {len(history)}")
    
    st.subheader("About")
    st.markdown("""
    **Wrist X-ray AI Analysis System**
    
    This application uses two AI models:
    - **Classification Model**: Detects if X-ray is Normal or Abnormal
    - **Detection Model**: Locates and highlights fractures with bounding boxes
    
    For research purposes only.
    """)


# Main app
def main():
    """Main application entry point"""
    # Sidebar navigation
    st.sidebar.title("🦴 Wrist X-ray AI")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        ["Single Image", "Batch Processing", "History", "Settings"],
        label_visibility="collapsed"
    )
    
    # Route to appropriate page
    if page == "Single Image":
        page_single_image()
    elif page == "Batch Processing":
        page_batch_processing()
    elif page == "History":
        page_history()
    elif page == "Settings":
        page_settings()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>Medical AI Analysis System | For research purposes only</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

