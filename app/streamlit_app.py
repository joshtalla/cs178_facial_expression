#!/usr/bin/env python3
"""
Emotion Detection Web App
A user-friendly Streamlit application for real-time emotion detection.
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import io
import base64
from datetime import datetime
import os
import sys

# Add the current directory to path for importing emotion_detector
current_dir = os.path.dirname(__file__)
sys.path.insert(0, current_dir)

from emotion_detector import EmotionDetector

# Page configuration
st.set_page_config(
    page_title="🎭 Emotion Detection App",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: bold;
    }
    
    .emotion-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_emotion_detector():
    """Load the emotion detector (cached for performance)"""
    with st.spinner("Loading emotion detection model..."):
        detector = EmotionDetector()
        if detector.model is None:
            st.error("❌ No trained model found! Please train a model first using the improved training pipeline.")
            st.info("💡 Run: `python improved/train_emotion_model.py` to train a model")
            return None
        return detector

def get_confidence_color_class(confidence):
    """Get CSS class based on confidence level"""
    if confidence >= 0.7:
        return "confidence-high"
    elif confidence >= 0.4:
        return "confidence-medium"
    else:
        return "confidence-low"

def create_emotion_chart(probabilities):
    """Create a bar chart of emotion probabilities"""
    emotions = list(probabilities.keys())
    probs = list(probabilities.values())
    
    # Create DataFrame for plotly
    df = pd.DataFrame({
        'Emotion': emotions,
        'Probability': probs
    })
    
    # Sort by probability
    df = df.sort_values('Probability', ascending=True)
    
    # Create horizontal bar chart
    fig = px.bar(
        df, 
        x='Probability', 
        y='Emotion',
        orientation='h',
        title="Emotion Probability Distribution",
        color='Probability',
        color_continuous_scale='viridis',
        text='Probability'
    )
    
    # Update layout
    fig.update_layout(
        height=400,
        showlegend=False,
        title_x=0.5,
        xaxis_title="Probability",
        yaxis_title="Emotion"
    )
    
    # Format text on bars
    fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
    
    return fig

def create_emotion_pie_chart(probabilities):
    """Create a pie chart of emotion probabilities"""
    emotions = list(probabilities.keys())
    probs = list(probabilities.values())
    
    fig = go.Figure(data=[go.Pie(
        labels=emotions,
        values=probs,
        hole=.3,
        textinfo='label+percent',
        textfont_size=12
    )])
    
    fig.update_layout(
        title_text="Emotion Distribution",
        title_x=0.5,
        height=400
    )
    
    return fig

def process_uploaded_image(uploaded_file, detector):
    """Process an uploaded image file"""
    try:
        # Read the image
        image = Image.open(uploaded_file)
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convert PIL image to numpy array
        image_array = np.array(image)
        
        # Create progress bar for processing
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step 1: Face detection
        status_text.text("🔍 Detecting faces...")
        progress_bar.progress(25)
        
        # Step 2: Emotion prediction  
        status_text.text("🎭 Analyzing emotions...")
        progress_bar.progress(50)
        
        # Predict emotion
        results = detector.predict_emotion_with_face_detection(image_array)
        
        # Step 3: Drawing results
        status_text.text("🎨 Drawing results...")
        progress_bar.progress(75)
        
        # Draw emotions on image
        processed_image = detector.draw_emotion_on_image(image_array, results)
        
        # Step 4: Complete
        status_text.text("✅ Processing complete!")
        progress_bar.progress(100)
        
        # Clear progress indicators after a brief pause
        import time
        time.sleep(0.5)
        progress_bar.empty()
        status_text.empty()
        
        return processed_image, results
        
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        return None, None

def webcam_capture():
    """Webcam capture functionality"""
    st.subheader("📸 Webcam Emotion Detection")
    
    # Create columns for webcam controls
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        camera_input = st.camera_input("Take a picture to detect emotions!")
    
    if camera_input is not None:
        detector = load_emotion_detector()
        if detector is None:
            return
        
        # Process the captured image
        processed_image, results = process_uploaded_image(camera_input, detector)
        
        if processed_image is not None and results:
            # Display results
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.image(processed_image, caption="Emotion Detection Result", use_column_width=True)
            
            with col2:
                for i, result in enumerate(results):
                    if 'error' not in result:
                        emotion = result['emotion']
                        confidence = result['confidence']
                        
                        # Display main emotion
                        confidence_class = get_confidence_color_class(confidence)
                        
                        st.markdown(f"""
                        <div class="emotion-card">
                            <h3>🎭 Detected Emotion</h3>
                            <h2>{emotion.title()}</h2>
                            <p class="{confidence_class}">Confidence: {confidence:.1%}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Show probability chart if available
                        if 'probabilities' in result:
                            fig = create_emotion_chart(result['probabilities'])
                            st.plotly_chart(fig, use_container_width=True)

def file_upload():
    """File upload functionality"""
    st.subheader("📁 Upload Image for Emotion Detection")
    
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['png', 'jpg', 'jpeg'],
        help="Upload a clear image with visible faces for best results"
    )
    
    if uploaded_file is not None:
        detector = load_emotion_detector()
        if detector is None:
            return
        
        # Show original image
        st.subheader("Original Image")
        original_image = Image.open(uploaded_file)
        st.image(original_image, caption="Uploaded Image", use_column_width=True)
        
        # Process the image
        with st.spinner("Analyzing emotions..."):
            processed_image, results = process_uploaded_image(uploaded_file, detector)
        
        if processed_image is not None and results:
            st.subheader("🎭 Emotion Detection Results")
            
            # Display processed image
            st.image(processed_image, caption="Emotion Detection Result", use_column_width=True)
            
            # Display results for each face
            for i, result in enumerate(results):
                if 'error' not in result:
                    emotion = result['emotion']
                    confidence = result['confidence']
                    face_detected = result.get('face_detected', False)
                    
                    # Create expandable section for each face
                    face_label = f"Face {i+1}" if face_detected else "Full Image Analysis"
                    with st.expander(f"🎭 {face_label} - {emotion.title()} ({confidence:.1%})"):
                        
                        col1, col2 = st.columns([1, 1])
                        
                        with col1:
                            st.markdown(f"""
                            **Detected Emotion:** {emotion.title()}  
                            **Confidence:** {confidence:.1%}  
                            **Face Detected:** {'✅ Yes' if face_detected else '❌ No'}  
                            **Timestamp:** {result.get('timestamp', 'N/A')}
                            """)
                        
                        with col2:
                            if 'probabilities' in result:
                                # Create mini charts
                                fig_bar = create_emotion_chart(result['probabilities'])
                                st.plotly_chart(fig_bar, use_container_width=True)
                else:
                    st.error(f"Error in processing: {result.get('error', 'Unknown error')}")

def real_time_analysis():
    """Real-time webcam analysis (simulation)"""
    st.subheader("🎥 Real-Time Emotion Analysis")
    
    st.info("📹 Real-time webcam analysis is available through the desktop application or by running the emotion detector directly.")
    
    with st.expander("🔧 How to use real-time analysis"):
        st.markdown("""
        **Option 1: Desktop Application**
        ```bash
        python app/emotion_detector.py
        ```
        
        **Option 2: Desktop GUI Application**
        ```bash
        python app/desktop_app.py
        ```
        
        **Controls:**
        - Press 'q' to quit
        - Press 's' to save current frame
        - Real-time emotion detection on detected faces
        """)
    
    # Simulation of real-time stats
    st.subheader("📊 Sample Real-Time Statistics")
    
    # Generate sample data for demonstration
    sample_emotions = ['happy', 'neutral', 'surprised', 'sad', 'angry']
    sample_data = pd.DataFrame({
        'Time': pd.date_range(start='2024-01-01 12:00:00', periods=50, freq='5S'),
        'Emotion': np.random.choice(sample_emotions, 50),
        'Confidence': np.random.uniform(0.6, 0.95, 50)
    })
    
    # Create time series chart
    fig = px.line(
        sample_data, 
        x='Time', 
        y='Confidence', 
        color='Emotion',
        title="Sample Real-Time Emotion Detection Timeline"
    )
    
    st.plotly_chart(fig, use_container_width=True)

def emotion_history():
    """Display emotion detection history"""
    st.subheader("📈 Emotion Detection History")
    
    st.info("🚧 This feature will track your emotion detection history across sessions.")
    
    # Placeholder for history functionality
    if st.button("🗑️ Clear History"):
        st.success("History cleared!")
    
    # Sample history data
    sample_history = pd.DataFrame({
        'Timestamp': pd.date_range(start='2024-01-01', periods=10, freq='1H'),
        'Dominant_Emotion': np.random.choice(['happy', 'neutral', 'surprised', 'sad'], 10),
        'Confidence': np.random.uniform(0.5, 0.9, 10),
        'Faces_Detected': np.random.randint(1, 4, 10)
    })
    
    st.dataframe(sample_history, use_container_width=True)

def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🎭 Emotion Detection App</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🎛️ Control Panel")
        
        # Model status
        detector = load_emotion_detector()
        if detector is not None:
            st.success("✅ Model loaded successfully!")
            st.info(f"📊 Emotions: {', '.join(detector.classes) if detector.classes else 'Unknown'}")
        else:
            st.error("❌ No model available")
            st.stop()
        
        st.markdown("---")
        
        # Instructions
        st.markdown("""
        ### 📖 Instructions
        
        **📸 Webcam:** Take a live photo
        **📁 Upload:** Select an image file  
        **🎥 Real-time:** Live analysis info
        **📈 History:** View past detections
        
        ### 💡 Tips
        - Ensure good lighting
        - Face should be clearly visible
        - Look directly at camera
        - Remove sunglasses/masks
        """)
        
        st.markdown("---")
        
        # About
        with st.expander("ℹ️ About"):
            st.markdown("""
            This app uses a deep learning model trained on facial expression data 
            to detect emotions in real-time.
            
            **Supported emotions:**
            - 😊 Happy
            - 😢 Sad  
            - 😠 Angry
            - 😲 Surprised
            - 😨 Fearful
            - 🤢 Disgusted
            - 😐 Neutral
            - 😤 Contempt
            """)
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📸 Webcam", "📁 Upload Image", "🎥 Real-Time Info", "📈 History"])
    
    with tab1:
        webcam_capture()
    
    with tab2:
        file_upload()
    
    with tab3:
        real_time_analysis()
    
    with tab4:
        emotion_history()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "🎭 Emotion Detection App | Built with Streamlit & TensorFlow"
        "</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()