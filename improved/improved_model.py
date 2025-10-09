import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import EfficientNetB0, ResNet50V2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class EmotionCNNModel:
    def __init__(self, input_shape=(64, 64, 1), num_classes=7, model_type='custom'):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_type = model_type
        self.model = None
        self.history = None
        
    def create_custom_cnn(self):
        """Create a custom CNN optimized for emotion recognition"""
        model = models.Sequential([
            # First Conv Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Conv Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Conv Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth Conv Block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),  # Better than Flatten
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def create_transfer_learning_model(self, base_model_name='efficientnet'):
        """Create a model using transfer learning"""
        if base_model_name == 'efficientnet':
            # Convert grayscale to RGB for pretrained models
            inputs = layers.Input(shape=self.input_shape)
            if self.input_shape[-1] == 1:
                x = layers.Lambda(lambda x: tf.repeat(x, 3, axis=-1))(inputs)
            else:
                x = inputs
            
            base_model = EfficientNetB0(
                weights='imagenet',
                include_top=False,
                input_shape=(self.input_shape[0], self.input_shape[1], 3)
            )
            
            # Freeze base model initially
            base_model.trainable = False
            
            x = base_model(x)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dense(512, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.5)(x)
            x = layers.Dense(256, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.3)(x)
            outputs = layers.Dense(self.num_classes, activation='softmax')(x)
            
            model = models.Model(inputs, outputs)
            
        return model, base_model
    
    def build_model(self):
        """Build the specified model type"""
        if self.model_type == 'custom':
            self.model = self.create_custom_cnn()
        elif self.model_type == 'transfer':
            self.model, self.base_model = self.create_transfer_learning_model()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return self.model
    
    def compile_model(self, learning_rate=0.001, optimizer_type='adam'):
        """Compile the model with appropriate optimizer and loss"""
        if optimizer_type == 'adam':
            optimizer = optimizers.Adam(learning_rate=learning_rate)
        elif optimizer_type == 'adamw':
            optimizer = optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4)
        else:
            optimizer = optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name='top_2_accuracy')]
        )
        
        return self.model
    
    def get_callbacks(self, model_name='emotion_model', patience=10):
        """Get training callbacks"""
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                f'{model_name}_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        return callbacks_list
    
    def train(self, X_train, y_train, X_val, y_val, 
             epochs=50, batch_size=32, class_weights=None):
        """Train the model"""
        callbacks_list = self.get_callbacks()
        
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks_list,
            class_weight=class_weights,
            verbose=1
        )
        
        return self.history
    
    def fine_tune(self, X_train, y_train, X_val, y_val, 
                  epochs=20, learning_rate=1e-5):
        """Fine-tune the model (for transfer learning)"""
        if self.model_type != 'transfer':
            print("Fine-tuning is only available for transfer learning models")
            return
        
        # Unfreeze the base model
        self.base_model.trainable = True
        
        # Use a lower learning rate for fine-tuning
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name='top_2_accuracy')]
        )
        
        callbacks_list = self.get_callbacks('emotion_model_finetuned', patience=5)
        
        history_finetune = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks_list,
            verbose=1
        )
        
        return history_finetune
    
    def evaluate_model(self, X_test, y_test, class_names):
        """Comprehensive model evaluation"""
        # Get predictions
        y_pred_proba = self.model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        test_loss, test_accuracy, test_top2 = self.model.evaluate(X_test, y_test, verbose=0)
        
        print(f"Test Results:")
        print(f"  Loss: {test_loss:.4f}")
        print(f"  Accuracy: {test_accuracy:.4f}")
        print(f"  Top-2 Accuracy: {test_top2:.4f}")
        
        # Classification report
        print("\\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=class_names))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()
        
        return {
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'confusion_matrix': cm,
            'test_accuracy': test_accuracy,
            'test_loss': test_loss
        }
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history found. Train the model first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        
        # Top-2 Accuracy
        if 'top_2_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['top_2_accuracy'], label='Training')
            axes[1, 0].plot(self.history.history['val_top_2_accuracy'], label='Validation')
            axes[1, 0].set_title('Top-2 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-2 Accuracy')
            axes[1, 0].legend()
        
        # Learning rate (if available)
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
        
        plt.tight_layout()
        plt.show()
    
    def predict_emotion(self, image, class_names):
        """Predict emotion for a single image"""
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        prediction = self.model.predict(image, verbose=0)
        predicted_class = np.argmax(prediction[0])
        confidence = prediction[0][predicted_class]
        
        return class_names[predicted_class], confidence, prediction[0]

# Example usage function
def create_and_train_model(data, model_type='custom'):
    """Create and train an emotion recognition model"""
    
    # Extract data
    X_train = data['X_train']
    X_val = data['X_val']
    X_test = data['X_test']
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    classes = data['classes']
    class_weights = data['class_weights']
    
    # Create model
    input_shape = X_train.shape[1:]
    num_classes = len(classes)
    
    emotion_model = EmotionCNNModel(
        input_shape=input_shape,
        num_classes=num_classes,
        model_type=model_type
    )
    
    # Build and compile
    model = emotion_model.build_model()
    emotion_model.compile_model(learning_rate=0.001)
    
    print(f"Model architecture:")
    model.summary()
    
    # Train
    print("Starting training...")
    history = emotion_model.train(
        X_train, y_train, X_val, y_val,
        epochs=50,
        batch_size=32,
        class_weights=class_weights
    )
    
    # Evaluate
    print("Evaluating model...")
    results = emotion_model.evaluate_model(X_test, y_test, classes)
    
    # Plot history
    emotion_model.plot_training_history()
    
    return emotion_model, results