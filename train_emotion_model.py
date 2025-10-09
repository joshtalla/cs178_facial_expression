#!/usr/bin/env python3
"""
Improved Emotion Recognition Training Pipeline
This script provides a complete training pipeline with all improvements integrated.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from datetime import datetime
import logging

# Import our custom modules
from config import get_config, print_config, save_config_to_file
from improved_data_load import convert_data_improved
from improved_model import EmotionCNNModel
from model_evaluation import evaluate_model_comprehensive

def setup_environment(config):
    """Set up the training environment"""
    
    # Set random seeds for reproducibility
    if config['project'].set_random_seeds:
        np.random.seed(config['project'].random_seed)
        tf.random.set_seed(config['project'].random_seed)
    
    # Configure GPU
    if config['project'].use_gpu:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                # Enable memory growth
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, config['project'].gpu_memory_growth)
                print(f"GPU(s) available: {len(gpus)}")
            except RuntimeError as e:
                print(f"GPU configuration error: {e}")
        else:
            print("No GPU detected, using CPU")
    
    # Set up logging
    if config['project'].save_logs:
        log_filename = os.path.join(
            config['project'].logs_dir, 
            f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        logging.basicConfig(
            level=getattr(logging, config['project'].log_level),
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_filename),
                logging.StreamHandler(sys.stdout)
            ]
        )
    else:
        logging.basicConfig(level=getattr(logging, config['project'].log_level))
    
    return logging.getLogger(__name__)

def load_and_prepare_data(config, logger):
    """Load and prepare the dataset"""
    logger.info("Starting data loading and preparation...")
    
    # Load data using improved data loader
    data = convert_data_improved()
    
    if data is None:
        logger.error("Data loading failed!")
        return None
    
    logger.info(f"Data loaded successfully:")
    logger.info(f"  Training samples: {data['X_train'].shape[0]}")
    logger.info(f"  Validation samples: {data['X_val'].shape[0]}")
    logger.info(f"  Test samples: {data['X_test'].shape[0]}")
    logger.info(f"  Classes: {data['classes']}")
    logger.info(f"  Input shape: {data['X_train'].shape[1:]}")
    
    return data

def create_and_compile_model(data, config, logger):
    """Create and compile the model"""
    logger.info(f"Creating {config['model'].model_type} model...")
    
    # Get model parameters
    input_shape = data['X_train'].shape[1:]
    num_classes = len(data['classes'])
    
    # Create model
    emotion_model = EmotionCNNModel(
        input_shape=input_shape,
        num_classes=num_classes,
        model_type=config['model'].model_type
    )
    
    # Build model
    model = emotion_model.build_model()
    
    # Compile model
    emotion_model.compile_model(
        learning_rate=config['training'].learning_rate,
        optimizer_type=config['training'].optimizer
    )
    
    # Print model summary
    logger.info("Model architecture:")
    model.summary(print_fn=logger.info)
    
    return emotion_model

def train_model(emotion_model, data, config, logger):
    """Train the model"""
    logger.info("Starting model training...")
    
    # Prepare class weights if enabled
    class_weights = data['class_weights'] if config['training'].use_class_weights else None
    
    # Train the model
    history = emotion_model.train(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        epochs=config['training'].epochs,
        batch_size=config['training'].batch_size,
        class_weights=class_weights
    )
    
    logger.info("Training completed!")
    
    # Save the trained model
    model_path = os.path.join(config['project'].model_save_dir, 'emotion_model_final.h5')
    emotion_model.model.save(model_path)
    logger.info(f"Model saved to {model_path}")
    
    return history

def fine_tune_model(emotion_model, data, config, logger):
    """Fine-tune the model if transfer learning is used"""
    if config['model'].model_type != 'transfer':
        logger.info("Skipping fine-tuning (not a transfer learning model)")
        return None
    
    logger.info("Starting fine-tuning...")
    
    # Fine-tune the model
    history_finetune = emotion_model.fine_tune(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        epochs=config['model'].fine_tune_epochs,
        learning_rate=config['model'].fine_tune_lr
    )
    
    logger.info("Fine-tuning completed!")
    
    # Save the fine-tuned model
    model_path = os.path.join(config['project'].model_save_dir, 'emotion_model_finetuned.h5')
    emotion_model.model.save(model_path)
    logger.info(f"Fine-tuned model saved to {model_path}")
    
    return history_finetune

def evaluate_model(emotion_model, data, config, logger):
    """Evaluate the trained model"""
    logger.info("Starting comprehensive model evaluation...")
    
    # Comprehensive evaluation
    results = evaluate_model_comprehensive(
        emotion_model.model,
        data['X_test'],
        data['y_test'],
        data['classes']
    )
    
    # Log key results
    logger.info(f"Final test accuracy: {results['accuracy']:.4f}")
    logger.info(f"Macro-averaged F1-score: {results['f1_macro']:.4f}")
    
    # Plot training history if evaluation config allows
    if config['evaluation'].plot_training_history:
        emotion_model.plot_training_history()
    
    return results

def save_experiment_results(data, config, results, history, logger):
    """Save experiment results and metadata"""
    logger.info("Saving experiment results...")
    
    # Create experiment directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_dir = os.path.join(config['project'].output_dir, f"experiment_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Save configuration
    config_path = os.path.join(experiment_dir, 'config.json')
    save_config_to_file(config_path)
    
    # Save training history
    if history is not None:
        history_path = os.path.join(experiment_dir, 'training_history.npz')
        np.savez(history_path, **history.history)
        logger.info(f"Training history saved to {history_path}")
    
    # Save evaluation results
    results_path = os.path.join(experiment_dir, 'evaluation_results.npz')
    np.savez(results_path, 
             predictions=results['y_pred'],
             probabilities=results['y_pred_proba'],
             test_accuracy=results['accuracy'],
             test_f1=results['f1_macro'])
    logger.info(f"Evaluation results saved to {results_path}")
    
    # Save class information
    classes_path = os.path.join(experiment_dir, 'classes.txt')
    with open(classes_path, 'w') as f:
        for i, class_name in enumerate(data['classes']):
            f.write(f"{i}: {class_name}\\n")
    
    logger.info(f"Experiment results saved to {experiment_dir}")
    
    return experiment_dir

def main():
    """Main training pipeline"""
    print("=" * 80)
    print("EMOTION RECOGNITION TRAINING PIPELINE")
    print("=" * 80)
    
    try:
        # Load configuration
        config = get_config()
        print_config()
        
        # Set up environment
        logger = setup_environment(config)
        logger.info("Starting emotion recognition training pipeline...")
        
        # Load and prepare data
        data = load_and_prepare_data(config, logger)
        if data is None:
            logger.error("Failed to load data. Exiting.")
            return
        
        # Create and compile model
        emotion_model = create_and_compile_model(data, config, logger)
        
        # Train model
        history = train_model(emotion_model, data, config, logger)
        
        # Fine-tune if applicable
        history_finetune = fine_tune_model(emotion_model, data, config, logger)
        
        # Evaluate model
        results = evaluate_model(emotion_model, data, config, logger)
        
        # Save experiment results
        experiment_dir = save_experiment_results(data, config, results, history, logger)
        
        logger.info("=" * 60)
        logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info(f"Final test accuracy: {results['accuracy']:.4f}")
        logger.info(f"Results saved to: {experiment_dir}")
        logger.info("=" * 60)
        
        return emotion_model, results, experiment_dir
        
    except Exception as e:
        logger.error(f"Error in training pipeline: {str(e)}")
        raise

if __name__ == "__main__":
    # Run the complete training pipeline
    model, results, output_dir = main()