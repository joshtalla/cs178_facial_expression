#!/usr/bin/env python3
"""
Desktop Emotion Detection Application
A user-friendly tkinter GUI application for emotion detection with webcam and file upload.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter import PhotoImage
import cv2
from PIL import Image, ImageTk
import numpy as np
import threading
import queue
import os
import sys
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib
matplotlib.use('TkAgg')

# Add the current directory to path for importing emotion_detector
current_dir = os.path.dirname(__file__)
sys.path.insert(0, current_dir)

from emotion_detector import EmotionDetector

class EmotionDetectionApp:
    """Desktop Emotion Detection Application"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🎭 Emotion Detection App")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        # Initialize variables
        self.detector = None
        self.cap = None
        self.is_webcam_running = False
        self.video_frame = None
        self.current_results = []
        
        # Threading
        self.frame_queue = queue.Queue()
        self.result_queue = queue.Queue()
        
        # Create GUI
        self.create_widgets()
        self.load_model()
        
        # Start the GUI update loop
        self.update_gui()
    
    def create_widgets(self):
        """Create and arrange GUI widgets"""
        
        # Main title
        title_frame = tk.Frame(self.root, bg='#f0f0f0')
        title_frame.pack(pady=10)
        
        title_label = tk.Label(
            title_frame, 
            text="🎭 Emotion Detection App", 
            font=('Arial', 24, 'bold'),
            bg='#f0f0f0',
            fg='#2c3e50'
        )
        title_label.pack()
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Webcam tab
        self.create_webcam_tab()
        
        # File upload tab
        self.create_file_tab()
        
        # Results tab
        self.create_results_tab()
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = tk.Label(
            self.root, 
            textvariable=self.status_var, 
            relief=tk.SUNKEN, 
            anchor=tk.W,
            bg='#ecf0f1'
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def create_webcam_tab(self):
        """Create webcam tab"""
        webcam_frame = ttk.Frame(self.notebook)
        self.notebook.add(webcam_frame, text="📹 Webcam")
        
        # Controls frame
        controls_frame = tk.Frame(webcam_frame, bg='#ecf0f1')
        controls_frame.pack(fill='x', padx=5, pady=5)
        
        # Webcam controls
        self.start_button = tk.Button(
            controls_frame, 
            text="▶️ Start Webcam", 
            command=self.start_webcam,
            bg='#27ae60',
            fg='white',
            font=('Arial', 12, 'bold'),
            padx=20
        )
        self.start_button.pack(side='left', padx=5)
        
        self.stop_button = tk.Button(
            controls_frame, 
            text="⏹️ Stop Webcam", 
            command=self.stop_webcam,
            bg='#e74c3c',
            fg='white',
            font=('Arial', 12, 'bold'),
            padx=20,
            state='disabled'
        )
        self.stop_button.pack(side='left', padx=5)
        
        self.capture_button = tk.Button(
            controls_frame, 
            text="📸 Capture", 
            command=self.capture_frame,
            bg='#3498db',
            fg='white',
            font=('Arial', 12, 'bold'),
            padx=20,
            state='disabled'
        )
        self.capture_button.pack(side='left', padx=5)
        
        # Main content frame
        content_frame = tk.Frame(webcam_frame)
        content_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Video frame
        video_label_frame = tk.LabelFrame(content_frame, text="Live Video", font=('Arial', 12, 'bold'))
        video_label_frame.pack(side='left', fill='both', expand=True, padx=5)
        
        self.video_label = tk.Label(video_label_frame, bg='black')
        self.video_label.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Results frame
        results_label_frame = tk.LabelFrame(content_frame, text="Live Results", font=('Arial', 12, 'bold'))
        results_label_frame.pack(side='right', fill='y', padx=5)
        results_label_frame.configure(width=300)
        
        # Emotion display
        self.emotion_var = tk.StringVar()
        self.emotion_var.set("No emotion detected")
        emotion_label = tk.Label(
            results_label_frame, 
            textvariable=self.emotion_var,
            font=('Arial', 16, 'bold'),
            bg='#f8f9fa',
            pady=10
        )
        emotion_label.pack(fill='x', padx=5, pady=5)
        
        # Confidence display
        self.confidence_var = tk.StringVar()
        self.confidence_var.set("Confidence: 0%")
        confidence_label = tk.Label(
            results_label_frame, 
            textvariable=self.confidence_var,
            font=('Arial', 12),
            bg='#f8f9fa'
        )
        confidence_label.pack(fill='x', padx=5, pady=5)
        
        # Face detection status
        self.face_var = tk.StringVar()
        self.face_var.set("Face: Not detected")
        face_label = tk.Label(
            results_label_frame, 
            textvariable=self.face_var,
            font=('Arial', 12),
            bg='#f8f9fa'
        )
        face_label.pack(fill='x', padx=5, pady=5)
    
    def create_file_tab(self):
        """Create file upload tab"""
        file_frame = ttk.Frame(self.notebook)
        self.notebook.add(file_frame, text="📁 Upload")
        
        # Upload button
        upload_frame = tk.Frame(file_frame, bg='#ecf0f1')
        upload_frame.pack(fill='x', padx=5, pady=5)
        
        upload_button = tk.Button(
            upload_frame, 
            text="📁 Select Image", 
            command=self.upload_image,
            bg='#9b59b6',
            fg='white',
            font=('Arial', 12, 'bold'),
            padx=20
        )
        upload_button.pack(side='left', padx=5)
        
        # Content frame
        content_frame = tk.Frame(file_frame)
        content_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Image display frame
        image_label_frame = tk.LabelFrame(content_frame, text="Uploaded Image", font=('Arial', 12, 'bold'))
        image_label_frame.pack(side='left', fill='both', expand=True, padx=5)
        
        self.image_label = tk.Label(image_label_frame, bg='white', text="No image loaded")
        self.image_label.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Results frame for uploaded image
        upload_results_frame = tk.LabelFrame(content_frame, text="Detection Results", font=('Arial', 12, 'bold'))
        upload_results_frame.pack(side='right', fill='y', padx=5)
        upload_results_frame.configure(width=300)
        
        self.upload_results_text = tk.Text(
            upload_results_frame, 
            wrap='word', 
            font=('Arial', 10),
            state='disabled'
        )
        self.upload_results_text.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Scrollbar for results
        scrollbar = tk.Scrollbar(upload_results_frame)
        scrollbar.pack(side='right', fill='y')
        self.upload_results_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.upload_results_text.yview)
    
    def create_results_tab(self):
        """Create results visualization tab"""
        results_frame = ttk.Frame(self.notebook)
        self.notebook.add(results_frame, text="📊 Analysis")
        
        # Create matplotlib figure
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(12, 6))
        self.fig.patch.set_facecolor('#f0f0f0')
        
        # Create canvas
        self.canvas = FigureCanvasTkAgg(self.fig, results_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=5, pady=5)
        
        # Initialize empty plots
        self.update_results_plots([])
    
    def load_model(self):
        """Load the emotion detection model"""
        try:
            self.status_var.set("Loading model...")
            self.detector = EmotionDetector()
            
            if self.detector.model is None:
                messagebox.showerror(
                    "Model Error", 
                    "No trained model found!\n\nPlease train a model first using:\npython improved/train_emotion_model.py"
                )
                self.status_var.set("No model loaded")
                return False
            
            self.status_var.set(f"Model loaded - Classes: {', '.join(self.detector.classes)}")
            return True
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            self.status_var.set("Model loading failed")
            return False
    
    def start_webcam(self):
        """Start webcam capture"""
        if self.detector is None or self.detector.model is None:
            messagebox.showerror("Error", "No model loaded!")
            return
        
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Cannot open webcam!")
                return
            
            self.is_webcam_running = True
            self.start_button.config(state='disabled')
            self.stop_button.config(state='normal')
            self.capture_button.config(state='normal')
            
            # Start webcam thread
            self.webcam_thread = threading.Thread(target=self.webcam_loop, daemon=True)
            self.webcam_thread.start()
            
            self.status_var.set("Webcam started")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start webcam: {str(e)}")
    
    def stop_webcam(self):
        """Stop webcam capture"""
        self.is_webcam_running = False
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.start_button.config(state='normal')
        self.stop_button.config(state='disabled')
        self.capture_button.config(state='disabled')
        
        # Clear video display
        self.video_label.config(image='', text="Webcam stopped")
        
        self.status_var.set("Webcam stopped")
    
    def webcam_loop(self):
        """Webcam capture loop (runs in separate thread)"""
        while self.is_webcam_running:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame, results = self.detector.process_webcam_frame(frame)
                
                # Put results in queue for GUI update
                self.frame_queue.put(processed_frame)
                self.result_queue.put(results)
                
            except Exception as e:
                print(f"Webcam loop error: {e}")
                break
    
    def capture_frame(self):
        """Capture current frame and save it"""
        if not self.is_webcam_running or self.video_frame is None:
            messagebox.showwarning("Warning", "No frame to capture!")
            return
        
        try:
            # Save frame
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"emotion_capture_{timestamp}.jpg"
            
            # Convert from RGB to BGR for saving
            frame_bgr = cv2.cvtColor(self.video_frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(filename, frame_bgr)
            
            messagebox.showinfo("Success", f"Frame saved as {filename}")
            self.status_var.set(f"Frame saved: {filename}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save frame: {str(e)}")
    
    def upload_image(self):
        """Upload and process an image file"""
        if self.detector is None or self.detector.model is None:
            messagebox.showerror("Error", "No model loaded!")
            return
        
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff")]
        )
        
        if not file_path:
            return
        
        try:
            # Load and display image
            image = Image.open(file_path)
            
            # Resize for display
            display_size = (400, 300)
            display_image = image.copy()
            display_image.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to tkinter format
            photo = ImageTk.PhotoImage(display_image)
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # Keep a reference
            
            # Process image with detailed progress
            self.status_var.set("🔍 Detecting faces...")
            self.root.update()  # Force GUI update
            
            # Convert to numpy array
            image_array = np.array(image)
            
            # Update status for emotion prediction
            self.status_var.set("🎭 Analyzing emotions...")
            self.root.update()
            
            # Predict emotions
            results = self.detector.predict_emotion_with_face_detection(image_array)
            
            # Update status for displaying results
            self.status_var.set("🎨 Preparing results...")
            self.root.update()
            
            # Display results
            self.display_upload_results(results)
            
            # Update analysis plots
            self.update_results_plots(results)
            
            # Final status update
            self.status_var.set("✅ Analysis complete!")
            
            self.status_var.set(f"Image processed - {len(results)} face(s) analyzed")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process image: {str(e)}")
            self.status_var.set("Image processing failed")
    
    def display_upload_results(self, results):
        """Display results in the upload tab"""
        self.upload_results_text.config(state='normal')
        self.upload_results_text.delete(1.0, tk.END)
        
        if not results:
            self.upload_results_text.insert(tk.END, "No emotions detected")
        else:
            for i, result in enumerate(results):
                if 'error' in result:
                    self.upload_results_text.insert(tk.END, f"Error: {result['error']}\\n\\n")
                    continue
                
                emotion = result['emotion']
                confidence = result['confidence']
                face_detected = result.get('face_detected', False)
                
                face_text = "Face detected" if face_detected else "No face detected"
                
                self.upload_results_text.insert(tk.END, f"Analysis {i+1}:\\n")
                self.upload_results_text.insert(tk.END, f"Emotion: {emotion.title()}\\n")
                self.upload_results_text.insert(tk.END, f"Confidence: {confidence:.1%}\\n")
                self.upload_results_text.insert(tk.END, f"Status: {face_text}\\n")
                
                if 'probabilities' in result:
                    self.upload_results_text.insert(tk.END, "\\nAll probabilities:\\n")
                    for emotion_name, prob in result['probabilities'].items():
                        self.upload_results_text.insert(tk.END, f"  {emotion_name}: {prob:.3f}\\n")
                
                self.upload_results_text.insert(tk.END, "\\n" + "-"*30 + "\\n\\n")
        
        self.upload_results_text.config(state='disabled')
    
    def update_results_plots(self, results):
        """Update the analysis plots"""
        # Clear previous plots
        self.ax1.clear()
        self.ax2.clear()
        
        if not results or not results[0] or 'error' in results[0]:
            self.ax1.text(0.5, 0.5, 'No data to display', ha='center', va='center', transform=self.ax1.transAxes)
            self.ax2.text(0.5, 0.5, 'No data to display', ha='center', va='center', transform=self.ax2.transAxes)
        else:
            # Use the first result for plotting
            result = results[0]
            
            if 'probabilities' in result:
                emotions = list(result['probabilities'].keys())
                probs = list(result['probabilities'].values())
                
                # Bar plot
                colors = plt.cm.viridis(np.linspace(0, 1, len(emotions)))
                bars = self.ax1.bar(emotions, probs, color=colors)
                self.ax1.set_title('Emotion Probabilities')
                self.ax1.set_ylabel('Probability')
                self.ax1.tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for bar, prob in zip(bars, probs):
                    height = bar.get_height()
                    self.ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                                f'{prob:.3f}', ha='center', va='bottom')
                
                # Pie chart
                self.ax2.pie(probs, labels=emotions, autopct='%1.1f%%', startangle=90)
                self.ax2.set_title('Emotion Distribution')
        
        # Adjust layout and refresh
        self.fig.tight_layout()
        self.canvas.draw()
    
    def update_gui(self):
        """Update GUI with webcam frames and results"""
        try:
            # Update video frame
            if not self.frame_queue.empty():
                frame = self.frame_queue.get_nowait()
                self.video_frame = frame
                
                # Convert frame for tkinter display
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                
                # Resize for display
                display_size = (640, 480)
                frame_pil.thumbnail(display_size, Image.Resampling.LANCZOS)
                
                # Convert to tkinter format
                photo = ImageTk.PhotoImage(frame_pil)
                self.video_label.config(image=photo)
                self.video_label.image = photo  # Keep a reference
            
            # Update results
            if not self.result_queue.empty():
                results = self.result_queue.get_nowait()
                self.current_results = results
                
                if results and len(results) > 0 and 'error' not in results[0]:
                    result = results[0]  # Use first face result
                    
                    emotion = result['emotion']
                    confidence = result['confidence']
                    face_detected = result.get('face_detected', False)
                    
                    self.emotion_var.set(f"😊 {emotion.title()}")
                    self.confidence_var.set(f"Confidence: {confidence:.1%}")
                    self.face_var.set(f"Face: {'✅ Detected' if face_detected else '❌ Not detected'}")
                    
                    # Update analysis plots
                    self.update_results_plots(results)
                else:
                    self.emotion_var.set("No emotion detected")
                    self.confidence_var.set("Confidence: 0%")
                    self.face_var.set("Face: Not detected")
        
        except queue.Empty:
            pass
        except Exception as e:
            print(f"GUI update error: {e}")
        
        # Schedule next update
        self.root.after(50, self.update_gui)  # Update every 50ms
    
    def on_closing(self):
        """Handle application closing"""
        if self.is_webcam_running:
            self.stop_webcam()
        self.root.destroy()

def main():
    """Main function to run the desktop app"""
    root = tk.Tk()
    app = EmotionDetectionApp(root)
    
    # Handle window closing
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start the GUI
    root.mainloop()

if __name__ == "__main__":
    main()