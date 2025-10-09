# 🎭 Emotion Detection Applications

This directory contains multiple user-friendly applications for real-time emotion detection using the trained emotion recognition model.

## 📁 Files Overview

```
app/
├── emotion_detector.py      # Core emotion detection module
├── streamlit_app.py        # Web-based Streamlit application  
├── desktop_app.py          # Desktop GUI application (tkinter)
├── app_launcher.py         # Easy launcher for all apps
├── requirements.txt        # App-specific dependencies
└── README.md              # This file
```

## 🚀 Quick Start

### Option 1: Use the Launcher (Recommended)
```bash
cd app
python app_launcher.py
```

### Option 2: Launch Specific Apps Directly

**🌐 Web App (Streamlit):**
```bash
cd app
python app_launcher.py --web
# OR
streamlit run streamlit_app.py
```

**🖥️ Desktop App:**
```bash
cd app
python app_launcher.py --desktop
# OR
python desktop_app.py
```

**🎥 Console Detector:**
```bash
cd app
python app_launcher.py --console
# OR
python emotion_detector.py
```

## 📋 Prerequisites

1. **Trained Model Required**: You need a trained emotion recognition model in the `models/` directory
   ```bash
   # Train a model first
   cd ../improved
   python train_emotion_model.py
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   # OR install individual packages:
   pip install streamlit opencv-python tensorflow matplotlib plotly pillow
   ```

3. **Camera Access**: For webcam features, ensure your camera is not being used by other applications

## 🎯 Application Features

### 🌐 Streamlit Web App (`streamlit_app.py`)

**Features:**
- 📸 **Webcam Capture**: Take photos using your browser camera
- 📁 **File Upload**: Upload images for emotion analysis
- 📊 **Interactive Charts**: Probability distributions and confidence scores
- 🎨 **Beautiful UI**: Modern web interface with real-time visualizations

**Best For:**
- Demo presentations
- Sharing with others via web browser
- Interactive data visualization
- Users who prefer web interfaces

**Usage:**
- Navigate to http://localhost:8501 after launching
- Use the tabs to switch between webcam and file upload
- View detailed analysis in the results tab

### 🖥️ Desktop GUI App (`desktop_app.py`)

**Features:**
- 🎥 **Real-time Webcam**: Live emotion detection with video feed
- 📸 **Frame Capture**: Save interesting moments with detected emotions
- 📁 **Image Upload**: Drag and drop or browse for image files
- 📈 **Live Charts**: Real-time probability charts and pie charts
- ⚡ **Fast Processing**: Optimized for real-time performance

**Best For:**
- Personal use and experimentation
- Real-time emotion monitoring
- Offline usage (no internet required)
- Users who prefer desktop applications

**Controls:**
- **▶️ Start Webcam**: Begin real-time detection
- **⏹️ Stop Webcam**: Stop camera feed
- **📸 Capture**: Save current frame with emotion overlay
- **📁 Select Image**: Upload an image file for analysis

### 🎥 Console Detector (`emotion_detector.py`)

**Features:**
- 🎮 **Keyboard Controls**: Simple keyboard interface
- ⚡ **Minimal Overhead**: Lightweight for testing
- 📸 **Frame Saving**: Press 's' to save frames
- 🔧 **Developer Friendly**: Good for debugging and testing

**Best For:**
- Quick testing and debugging
- Minimal system resource usage
- Command-line enthusiasts
- Integration with other scripts

**Controls:**
- **'q'**: Quit the application
- **'s'**: Save current frame with timestamp

## 🎨 Emotion Visualization

All applications provide rich emotion visualization:

- **🎯 Primary Emotion**: Largest detected emotion with confidence score
- **📊 Probability Charts**: Bar charts showing all emotion probabilities
- **🥧 Distribution Pie Charts**: Visual breakdown of emotion percentages
- **🎨 Color-Coded Results**: Different colors for different emotions
- **📈 Confidence Indicators**: Visual confidence level indicators

## 🎛️ Configuration and Customization

### Emotion Classes
The applications detect these emotions:
- 😊 **Happy** - Joy, contentment, positive emotions
- 😢 **Sad** - Sorrow, melancholy, negative emotions  
- 😠 **Angry** - Anger, frustration, irritation
- 😲 **Surprised** - Surprise, shock, amazement
- 😨 **Fearful** - Fear, anxiety, worry
- 🤢 **Disgusted** - Disgust, distaste, revulsion
- 😐 **Neutral** - Calm, no strong emotion
- 😤 **Contempt** - Disdain, scorn, superiority

### Performance Tuning

**For Real-time Apps:**
- Lower image resolution for faster processing
- Adjust frame skip rate in webcam loops
- Close other camera applications

**For Accuracy:**
- Ensure good lighting conditions
- Face should be clearly visible
- Remove sunglasses, masks, or obstructions
- Look directly at the camera

## 🔧 Troubleshooting

### Common Issues

**❌ "No model loaded" Error:**
```bash
# Solution: Train a model first
cd ../improved
python train_emotion_model.py
```

**❌ Camera Access Issues:**
- Close other applications using the camera
- Check camera permissions in your OS settings
- Try different camera indices (0, 1, 2) in the code

**❌ Package Import Errors:**
```bash
# Solution: Install missing packages
pip install -r requirements.txt
```

**❌ Streamlit Port Already in Use:**
```bash
# Solution: Use a different port
streamlit run streamlit_app.py --server.port 8502
```

### Performance Issues

**Slow Detection:**
- Reduce image size in config
- Use CPU-optimized model
- Close unnecessary applications

**High Memory Usage:**
- Reduce batch processing
- Clear model cache periodically
- Use smaller model architecture

## 🔗 Integration with Main Project

These applications automatically integrate with the improved emotion recognition system:

- **Model Loading**: Automatically finds and loads trained models from `../models/`
- **Configuration**: Uses settings from `../improved/config.py`
- **Data Processing**: Leverages improved preprocessing from `../improved/improved_data_load.py`

## 🚀 Advanced Usage

### Custom Model Integration
```python
from emotion_detector import EmotionDetector

# Load custom model
detector = EmotionDetector(model_path="path/to/your/model.h5")

# Process image
results = detector.predict_emotion_with_face_detection(image)
```

### Batch Processing
```python
# Process multiple images
for image_path in image_paths:
    image = cv2.imread(image_path)
    results = detector.predict_emotion_with_face_detection(image)
    print(f"{image_path}: {results[0]['emotion']}")
```

### Real-time Video Processing
```python
# Process video file
cap = cv2.VideoCapture("video.mp4")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    processed_frame, results = detector.process_webcam_frame(frame)
    # Save or display processed_frame
```

## 📈 Future Enhancements

Potential improvements and features to add:

- **🎬 Video File Processing**: Upload and analyze video files
- **📊 Emotion Timeline**: Track emotions over time
- **🔊 Audio Integration**: Combine with speech emotion recognition  
- **🌐 Cloud Deployment**: Deploy web app to cloud platforms
- **📱 Mobile App**: React Native or Flutter mobile version
- **🤖 API Server**: REST API for emotion detection service
- **📈 Analytics Dashboard**: Detailed emotion analytics and reports

## 🤝 Contributing

To add new features or improve existing apps:

1. Follow the existing code structure
2. Add proper error handling
3. Include user-friendly messages
4. Test with different image types and lighting conditions
5. Update this README with new features

---

💡 **Tip**: Start with the Streamlit web app for the best user experience, then try the desktop app for real-time processing!