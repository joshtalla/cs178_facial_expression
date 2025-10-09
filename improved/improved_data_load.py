import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from PIL import Image, ImageEnhance, ImageFilter
from collections import defaultdict
import cv2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class ImprovedDataLoader:
    def __init__(self, csv_path=None, image_dir=None, target_size=(64, 64)):
        self.csv_path = csv_path or os.path.join('data', 'legend.csv')
        self.image_dir = image_dir or 'images'
        self.target_size = target_size
        self.label_encoder = LabelEncoder()
        self.df = None
        self.classes = None
        
    def load_and_clean_data(self):
        """Load CSV data and clean emotion labels"""
        print("Loading and cleaning data...")
        self.df = pd.read_csv(self.csv_path)
        
        # Standardize emotion labels (convert to lowercase and fix inconsistencies)
        emotion_mapping = {
            'happiness': 'happy',
            'HAPPINESS': 'happy',
            'neutral': 'neutral',
            'NEUTRAL': 'neutral',
            'sadness': 'sad',
            'SADNESS': 'sad',
            'anger': 'angry',
            'ANGER': 'angry',
            'surprise': 'surprised',
            'SURPRISE': 'surprised',
            'fear': 'fearful',
            'FEAR': 'fearful',
            'disgust': 'disgusted',
            'DISGUST': 'disgusted',
            'contempt': 'contempt',
            'CONTEMPT': 'contempt'
        }
        
        self.df['emotion_clean'] = self.df['emotion'].map(emotion_mapping)
        
        # Remove rows with unmapped emotions
        before_count = len(self.df)
        self.df = self.df.dropna(subset=['emotion_clean'])
        after_count = len(self.df)
        
        if before_count != after_count:
            print(f"Removed {before_count - after_count} rows with unmapped emotions")
        
        # Create filepath column
        self.df['filepath'] = self.df['image'].apply(lambda x: os.path.join(self.image_dir, x))
        
        # Encode labels
        self.df['encoded_label'] = self.label_encoder.fit_transform(self.df['emotion_clean'])
        self.classes = self.label_encoder.classes_
        
        print(f"Cleaned emotion distribution:")
        print(self.df['emotion_clean'].value_counts())
        print(f"Final classes: {self.classes}")
        
        return self.df
    
    def preprocess_image(self, image_path, augment=False):
        """Enhanced image preprocessing with optional augmentation"""
        try:
            # Load image
            image = Image.open(image_path)
            
            # Convert to grayscale if needed
            if image.mode != 'L':
                image = image.convert('L')
            
            # Face detection and cropping (optional - requires opencv)
            try:
                img_array = np.array(image)
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                faces = face_cascade.detectMultiScale(img_array, 1.1, 4)
                
                if len(faces) > 0:
                    # Use the largest face detected
                    largest_face = max(faces, key=lambda x: x[2] * x[3])
                    x, y, w, h = largest_face
                    # Add some padding around the face
                    padding = int(0.2 * max(w, h))
                    x = max(0, x - padding)
                    y = max(0, y - padding)
                    w = min(img_array.shape[1] - x, w + 2*padding)
                    h = min(img_array.shape[0] - y, h + 2*padding)
                    
                    cropped = img_array[y:y+h, x:x+w]
                    image = Image.fromarray(cropped)
            except:
                # If face detection fails, continue with original image
                pass
            
            # Resize image
            image = image.resize(self.target_size, Image.Resampling.LANCZOS)
            
            # Optional augmentation for training data
            if augment:
                image = self.apply_augmentation(image)
            
            # Normalize pixel values
            image_array = np.array(image, dtype=np.float32) / 255.0
            
            # Add channel dimension for grayscale
            if len(image_array.shape) == 2:
                image_array = np.expand_dims(image_array, axis=-1)
            
            return image_array
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def apply_augmentation(self, image):
        """Apply random augmentation to an image"""
        # Random rotation
        if np.random.random() > 0.5:
            angle = np.random.uniform(-15, 15)
            image = image.rotate(angle, fillcolor=128)
        
        # Random brightness
        if np.random.random() > 0.5:
            enhancer = ImageEnhance.Brightness(image)
            factor = np.random.uniform(0.8, 1.2)
            image = enhancer.enhance(factor)
        
        # Random contrast
        if np.random.random() > 0.5:
            enhancer = ImageEnhance.Contrast(image)
            factor = np.random.uniform(0.8, 1.2)
            image = enhancer.enhance(factor)
        
        # Random horizontal flip (be careful with this for facial expressions)
        if np.random.random() > 0.8:  # Lower probability for faces
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
        
        return image
    
    def load_images_and_labels(self, augment_minority_classes=True, min_samples_per_class=500):
        """Load images with intelligent augmentation for minority classes"""
        if self.df is None:
            self.load_and_clean_data()
        
        images = []
        labels = []
        class_counts = defaultdict(int)
        
        # First pass: load all original images with progress bar
        print("🎭 Loading original images...")
        with tqdm(total=len(self.df), desc="Processing images", unit="img", 
                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") as pbar:
            
            for idx, row in self.df.iterrows():
                pbar.set_description(f"Processing {os.path.basename(row['filepath'])}")
                
                image_array = self.preprocess_image(row['filepath'], augment=False)
                if image_array is not None:
                    images.append(image_array)
                    labels.append(row['encoded_label'])
                    class_counts[row['encoded_label']] += 1
                
                pbar.update(1)
        
        print(f"✅ Loaded {len(images)} original images")
        
        # Second pass: augment minority classes if requested
        if augment_minority_classes:
            print("🎨 Augmenting minority classes...")
            
            # Calculate total augmentations needed
            total_augmentations = 0
            augmentation_plan = {}
            
            for class_idx, class_name in enumerate(self.classes):
                current_count = class_counts[class_idx]
                if current_count < min_samples_per_class:
                    needed_samples = min_samples_per_class - current_count
                    augmentation_plan[class_idx] = (class_name, current_count, needed_samples)
                    total_augmentations += needed_samples
            
            if total_augmentations > 0:
                with tqdm(total=total_augmentations, desc="Augmenting images", unit="aug",
                          bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") as pbar:
                    
                    for class_idx, (class_name, current_count, needed_samples) in augmentation_plan.items():
                        pbar.set_description(f"Augmenting {class_name}")
                        
                        class_images = self.df[self.df['encoded_label'] == class_idx]
                        print(f"📈 {class_name}: {current_count} → {min_samples_per_class} (+{needed_samples})")
                        
                        for _ in range(needed_samples):
                            # Randomly select an image from this class
                            random_row = class_images.sample(n=1).iloc[0]
                            augmented_image = self.preprocess_image(random_row['filepath'], augment=True)
                            
                            if augmented_image is not None:
                                images.append(augmented_image)
                                labels.append(class_idx)
                            
                            pbar.update(1)
                
                print(f"✅ Added {total_augmentations} augmented images")
            else:
                print("✅ No augmentation needed - all classes have sufficient samples")
        
        images = np.array(images)
        labels = np.array(labels)
        
        print(f"Final dataset shape: {images.shape}")
        print(f"Final class distribution:")
        final_counts = defaultdict(int)
        for label in labels:
            final_counts[label] += 1
        
        for class_idx, count in final_counts.items():
            print(f"  {self.classes[class_idx]}: {count}")
        
        return images, labels
    
    def get_class_weights(self, labels):
        """Calculate class weights for handling imbalanced data"""
        unique_labels = np.unique(labels)
        class_weights = compute_class_weight('balanced', classes=unique_labels, y=labels)
        return dict(zip(unique_labels, class_weights))
    
    def split_data(self, images, labels, test_size=0.2, val_size=0.2, random_state=42):
        """Split data into train, validation, and test sets"""
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            images, labels, test_size=test_size, random_state=random_state, stratify=labels
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
        )
        
        print(f"Data split:")
        print(f"  Train: {X_train.shape[0]} samples")
        print(f"  Validation: {X_val.shape[0]} samples")
        print(f"  Test: {X_test.shape[0]} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test

def convert_data_improved():
    """Main function to load and preprocess data"""
    loader = ImprovedDataLoader(target_size=(64, 64))  # Increased size for better features
    
    # Load and clean data
    loader.load_and_clean_data()
    
    # Load images with augmentation
    images, labels = loader.load_images_and_labels(
        augment_minority_classes=True,
        min_samples_per_class=300  # Adjust based on your needs
    )
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = loader.split_data(images, labels)
    
    # Get class weights
    class_weights = loader.get_class_weights(y_train)
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'classes': loader.classes,
        'class_weights': class_weights,
        'label_encoder': loader.label_encoder
    }

if __name__ == '__main__':
    print("Starting improved data conversion...")
    data = convert_data_improved()
    print("Data conversion completed successfully!")
    print(f"Classes: {data['classes']}")
    print(f"Class weights: {data['class_weights']}")