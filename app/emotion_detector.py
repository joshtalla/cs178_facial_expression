#!/usr/bin/env python3
"""
Emotion Detection Module
This module provides real-time emotion detection functionality for images and webcam feeds.
"""

import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import tensorflow as tf
from typing import Tuple, Dict, List, Optional
import json
from datetime import datetime

# Add the improved directory to the Python path
current_dir = os.path.dirname(__file__)
parent_dir = os.path.dirname(current_dir)
improved_dir = os.path.join(parent_dir, 'improved')
sys.path.insert(0, improved_dir)

try:
    from config import get_config
    from improved_data_load import ImprovedDataLoader
except ImportError as e:
    print(f"Warning: Could not import improved modules: {e}")
    print("Make sure you're running from the correct directory")

class EmotionDetector:
    """Real-time emotion detection class"""
    
    def __init__(self, model_path: Optional[str] = None, config_path: Optional[str] = None):
        """
        Initialize the emotion detector
        
        Args:
            model_path: Path to the trained model file
            config_path: Path to the configuration file
        """
        self.model = None
        self.classes = None
        self.face_cascade = None
        self.config = None
        
        # Load configuration
        try:
            from config import get_config
            self.config = get_config()
        except:
            print("Warning: Could not load configuration, using defaults")
            self.config = self._get_default_config()
        
        # Initialize face detection
        self._init_face_detection()
        
        # Load model if provided
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            self._find_and_load_model()
    
    def _get_default_config(self):
        """Get default configuration if config module is not available"""
        return {
            'data': type('obj', (object,), {
                'target_size': (64, 64)
            })(),
            'project': type('obj', (object,), {
                'model_save_dir': '../models'
            })()
        }
    
    def _init_face_detection(self):
        """Initialize face detection cascade"""
        try:
            # Try different possible locations for the cascade file
            cascade_paths = [
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
                'haarcascade_frontalface_default.xml',
                os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
            ]
            
            for path in cascade_paths:
                if os.path.exists(path):
                    self.face_cascade = cv2.CascadeClassifier(path)
                    break
            
            if self.face_cascade is None:
                print("Warning: Could not load face detection cascade")
                
        except Exception as e:
            print(f"Warning: Face detection initialization failed: {e}")
    
    def _find_and_load_model(self):
        """Find and load the most recent model"""
        model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
        
        if not os.path.exists(model_dir):
            print(f"Model directory not found: {model_dir}")
            return False
        
        # Look for model files
        model_files = []
        for file in os.listdir(model_dir):
            if file.endswith('.h5') or file.endswith('.keras'):
                model_files.append(os.path.join(model_dir, file))
        
        if not model_files:
            print("No model files found. Please train a model first.")
            return False
        
        # Use the most recent model
        latest_model = max(model_files, key=os.path.getmtime)
        return self.load_model(latest_model)
    
    def load_model(self, model_path: str) -> bool:
        """
        Load a trained emotion detection model
        
        Args:
            model_path: Path to the model file
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            print(f"Loading model from: {model_path}")
            self.model = tf.keras.models.load_model(model_path)
            
            # Try to load class names from a companion file
            classes_path = model_path.replace('.h5', '_classes.json').replace('.keras', '_classes.json')
            if os.path.exists(classes_path):
                with open(classes_path, 'r') as f:
                    self.classes = json.load(f)
            else:
                # Use default emotion classes
                self.classes = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
            
            print(f"Model loaded successfully. Classes: {self.classes}")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def preprocess_image(self, image: np.ndarray, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Preprocess an image for emotion detection
        
        Args:
            image: Input image as numpy array
            target_size: Target size for resizing (width, height)
            
        Returns:
            Preprocessed image ready for model prediction
        """
        if target_size is None:
            target_size = self.config['data'].target_size
        
        # Convert to PIL Image for easier manipulation
        if isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                # BGR to RGB conversion (OpenCV uses BGR)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
        
        # Convert to grayscale
        if image.mode != 'L':
            image = image.convert('L')
        
        # Resize
        image = image.resize(target_size, Image.Resampling.LANCZOS)
        
        # Convert to numpy array and normalize
        image_array = np.array(image, dtype=np.float32) / 255.0
        
        # Add channel dimension for grayscale
        if len(image_array.shape) == 2:
            image_array = np.expand_dims(image_array, axis=-1)
        
        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of face bounding boxes as (x, y, w, h) tuples
        """
        if self.face_cascade is None:
            return []
        
        # Convert to grayscale for face detection
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        
        return faces.tolist() if len(faces) > 0 else []
    
    def predict_emotion(self, image: np.ndarray, return_probabilities: bool = True) -> Dict:
        """
        Predict emotion from an image
        
        Args:
            image: Input image as numpy array
            return_probabilities: Whether to return probability scores for all classes
            
        Returns:
            Dictionary containing prediction results
        """
        if self.model is None:
            return {
                'error': 'No model loaded',
                'emotion': 'unknown',
                'confidence': 0.0
            }
        
        try:
            # Preprocess the image
            processed_image = self.preprocess_image(image)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Get the predicted class and confidence
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            emotion = self.classes[predicted_class_idx] if self.classes else f"Class_{predicted_class_idx}"
            
            result = {
                'emotion': emotion,
                'confidence': confidence,
                'timestamp': datetime.now().isoformat()
            }
            
            if return_probabilities:
                result['probabilities'] = {}
                for i, class_name in enumerate(self.classes):
                    result['probabilities'][class_name] = float(predictions[0][i])
            
            return result
            
        except Exception as e:
            return {
                'error': f'Prediction failed: {str(e)}',
                'emotion': 'unknown',
                'confidence': 0.0
            }
    
    def predict_emotion_with_face_detection(self, image: np.ndarray) -> List[Dict]:
        """
        Detect faces and predict emotions for each face
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of dictionaries, one for each detected face
        """
        faces = self.detect_faces(image)
        results = []
        
        if not faces:
            # No faces detected, try to predict on the whole image
            result = self.predict_emotion(image)
            result['face_box'] = None
            result['face_detected'] = False
            results.append(result)
        else:
            # Predict emotion for each detected face
            for i, (x, y, w, h) in enumerate(faces):
                # Extract face region
                face_image = image[y:y+h, x:x+w]
                
                # Predict emotion
                result = self.predict_emotion(face_image)
                result['face_box'] = (x, y, w, h)
                result['face_detected'] = True
                result['face_id'] = i
                
                results.append(result)
        
        return results
    
    def draw_emotion_on_image(self, image: np.ndarray, results: List[Dict]) -> np.ndarray:
        """
        Draw emotion predictions on the image
        
        Args:
            image: Input image
            results: List of prediction results from predict_emotion_with_face_detection
            
        Returns:
            Image with emotion labels drawn
        """
        # Make a copy of the image
        output_image = image.copy()
        
        for result in results:
            if 'error' in result:
                continue
            
            emotion = result['emotion']
            confidence = result['confidence']
            face_box = result.get('face_box')
            
            # Define colors for different emotions
            emotion_colors = {
                'happy': (0, 255, 0),      # Green
                'sad': (255, 0, 0),        # Blue
                'angry': (0, 0, 255),      # Red
                'surprised': (255, 255, 0), # Cyan
                'fearful': (128, 0, 128),  # Purple
                'disgusted': (0, 128, 128), # Olive
                'neutral': (128, 128, 128), # Gray
                'contempt': (255, 0, 255)   # Magenta
            }
            
            color = emotion_colors.get(emotion.lower(), (255, 255, 255))
            
            if face_box:
                x, y, w, h = face_box
                
                # Draw rectangle around face
                cv2.rectangle(output_image, (x, y), (x + w, y + h), color, 2)
                
                # Draw emotion label
                label = f"{emotion}: {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                
                # Draw background rectangle for text
                cv2.rectangle(output_image, 
                            (x, y - label_size[1] - 10), 
                            (x + label_size[0], y), 
                            color, -1)
                
                # Draw text
                cv2.putText(output_image, label, (x, y - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                # No face detected, draw label at top of image
                label = f"Emotion: {emotion} ({confidence:.2f})"
                cv2.putText(output_image, label, (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        return output_image
    
    def process_webcam_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Process a single webcam frame
        
        Args:
            frame: Webcam frame as numpy array
            
        Returns:
            Tuple of (processed_frame, emotion_results)
        """
        # Predict emotions
        results = self.predict_emotion_with_face_detection(frame)
        
        # Draw emotions on frame
        processed_frame = self.draw_emotion_on_image(frame, results)
        
        return processed_frame, results

def main():
    """Test the emotion detector"""
    print("Testing Emotion Detector...")
    
    detector = EmotionDetector()
    
    if detector.model is None:
        print("No model loaded. Please train a model first.")
        return
    
    # Test with webcam
    print("Starting webcam test. Press 'q' to quit, 's' to save current frame.")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame every few frames to reduce computational load
        if frame_count % 5 == 0:
            processed_frame, results = detector.process_webcam_frame(frame)
            
            # Print emotion results
            if results and frame_count % 15 == 0:  # Print every 15 frames
                for i, result in enumerate(results):
                    if 'error' not in result:
                        print(f"Face {i}: {result['emotion']} ({result['confidence']:.3f})")
        else:
            processed_frame = frame
        
        # Display frame
        cv2.imshow('Emotion Detection', processed_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"emotion_capture_{timestamp}.jpg"
            cv2.imwrite(filename, processed_frame)
            print(f"Frame saved as {filename}")
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam test completed.")

if __name__ == "__main__":
    main()