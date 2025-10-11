#!/usr/bin/env python3
"""
Main entry point for the Emotion Recognition project.
This script uses the improved implementation and provides easy access to all functionality.
"""

import sys
import os

# Add the improved directory to the Python path
improved_dir = os.path.join(os.path.dirname(__file__), 'improved')
sys.path.insert(0, improved_dir)

# Import the improved modules
from config import get_config, print_config, update_config, get_development_config, get_production_config
from improved_data_load import convert_data_improved
from improved_model import EmotionCNNModel, create_and_train_model
from model_evaluation import evaluate_model_comprehensive
from train_emotion_model import main as run_training_pipeline

def quick_start():
    """Quick start function for immediate training"""
    print("🚀 Starting Emotion Recognition Training (Quick Start)")
    print("=" * 60)
    
    # Use development config for faster training
    config = get_development_config()
    print("Using development configuration for faster training...")
    print_config()
    
    # Run the complete pipeline
    return run_training_pipeline()

def full_training():
    """Full training with production settings"""
    print("🎯 Starting Full Emotion Recognition Training")
    print("=" * 60)
    
    # Use production config for best results
    config = get_production_config()
    print("Using production configuration for best results...")
    print_config()
    
    # Run the complete pipeline
    return run_training_pipeline()

def custom_experiment(model_type='custom', epochs=30, batch_size=32, target_size=(64, 64)):
    """Run a custom experiment with specified parameters"""
    print(f"🧪 Starting Custom Experiment: {model_type} model")
    print("=" * 60)
    
    # Get base config and update with custom parameters
    config = get_config()
    update_config('model', model_type=model_type)
    update_config('training', epochs=epochs, batch_size=batch_size)
    update_config('data', target_size=target_size)
    
    print("Custom configuration:")
    print_config()
    
    # Run the complete pipeline
    return run_training_pipeline()

def compare_models():
    """Compare different model architectures"""
    print("📊 Comparing Model Architectures")
    print("=" * 60)
    
    results = {}
    
    # Test custom CNN
    print("\\n1. Testing Custom CNN...")
    try:
        model_custom, results_custom, _ = custom_experiment(
            model_type='custom', epochs=10, batch_size=32
        )
        results['custom_cnn'] = results_custom['accuracy']
        print(f"Custom CNN Accuracy: {results_custom['accuracy']:.4f}")
    except Exception as e:
        print(f"Custom CNN failed: {e}")
        results['custom_cnn'] = 0.0
    
    # Test transfer learning
    print("\\n2. Testing Transfer Learning...")
    try:
        model_transfer, results_transfer, _ = custom_experiment(
            model_type='transfer', epochs=10, batch_size=16
        )
        results['transfer_learning'] = results_transfer['accuracy']
        print(f"Transfer Learning Accuracy: {results_transfer['accuracy']:.4f}")
    except Exception as e:
        print(f"Transfer Learning failed: {e}")
        results['transfer_learning'] = 0.0
    
    # Summary
    print("\\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)
    for model_name, accuracy in results.items():
        print(f"{model_name.replace('_', ' ').title()}: {accuracy:.4f}")
    
    best_model = max(results, key=results.get)
    print(f"\\n🏆 Best Model: {best_model.replace('_', ' ').title()}")
    
    return results

def analyze_data_only():
    """Load and analyze the data without training"""
    print("📊 Data Analysis Only")
    print("=" * 60)
    
    # Load data using improved loader
    data = convert_data_improved()
    
    if data is None:
        print("❌ Failed to load data!")
        return None
    
    print("✅ Data loaded successfully!")
    print(f"Training samples: {data['X_train'].shape[0]}")
    print(f"Validation samples: {data['X_val'].shape[0]}")
    print(f"Test samples: {data['X_test'].shape[0]}")
    print(f"Classes: {data['classes']}")
    print(f"Input shape: {data['X_train'].shape[1:]}")
    print(f"Class weights: {data['class_weights']}")
    
    return data

def launch_emotion_app():
    """Launch the emotion detection applications"""
    print("🎭 Launching Emotion Detection Apps")
    print("=" * 60)
    
    # Check if we have app directory
    app_dir = os.path.join(os.path.dirname(__file__), 'app')
    if not os.path.exists(app_dir):
        print("❌ App directory not found!")
        return
    
    # Run the app launcher
    import subprocess
    try:
        subprocess.run([sys.executable, os.path.join(app_dir, 'app_launcher.py')])
    except Exception as e:
        print(f"❌ Failed to launch apps: {e}")
        print("💡 Try running manually: python app/app_launcher.py")

def show_help():
    """Show available commands"""
    print("🎓 Emotion Recognition - Available Commands")
    print("=" * 60)
    print("1. quick_start()          - Fast training with development settings")
    print("2. full_training()        - Complete training with production settings")
    print("3. custom_experiment()    - Custom training with your parameters")
    print("4. compare_models()       - Compare different model architectures")
    print("5. analyze_data_only()    - Load and analyze data without training")
    print("6. launch_emotion_app()   - 🎭 Launch emotion detection applications")
    print("7. show_help()            - Show this help message")
    print()
    print("📁 File Organization:")
    print("   - improved/            - ✅ Use these files (latest improvements)")
    print("   - original/            - 🔴 Reference only (original files)")
    print("   - app/                 - 🎭 User-friendly emotion detection apps")
    print("   - outputs/             - 📊 Training results and experiments")
    print("   - models/              - 💾 Saved model files")
    print()
    print("🎭 Emotion Detection Apps:")
    print("   - Web App (Streamlit)  - Browser-based interface")
    print("   - Desktop App (tkinter) - Native desktop application")
    print("   - Console Detector     - Command-line interface")
    print()
    print("📖 For detailed documentation, see:")
    print("   - PROJECT_STRUCTURE.md - Complete project organization")
    print("   - IMPROVEMENTS.md      - Detailed improvement guide")
    print("   - app/README.md        - Application usage guide")
    print("   - README.md            - Basic project information")

if __name__ == "__main__":
    print("🎭 Emotion Facial Recognition - Improved Implementation")
    print("=" * 60)
    
    # Show help by default
    show_help()
    
    print("\\n🚀 To get started quickly, run:")
    print("   python main.py")
    print("   >>> quick_start()  # Train a model")
    print("   >>> launch_emotion_app()  # Use the trained model")
    
    # For interactive use
    print("\\n💡 Available functions:")
    print("   quick_start(), full_training(), custom_experiment(), compare_models(), launch_emotion_app()")
    
    # Check for command line arguments
    import sys
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "quick":
            print("\\n🚀 Running quick_start()...")
            quick_start()
        elif command == "full":
            print("\\n🎯 Running full_training()...")
            full_training()
        elif command == "app":
            print("\\n🎭 Launching emotion apps...")
            launch_emotion_app()
        elif command == "analyze":
            print("\\n📊 Running data analysis...")
            analyze_data_only()
        elif command == "compare":
            print("\\n📊 Comparing models...")
            compare_models()
        elif command == "help":
            show_help()
        else:
            print(f"\\n❌ Unknown command: {command}")
            print("Available commands: quick, full, app, analyze, compare, help")
    else:
        print("\\n💡 Add a command argument to run functions directly:")
        print("   python main.py quick     # Run quick_start()")
        print("   python main.py full      # Run full_training()")
        print("   python main.py app       # Launch emotion detection apps")
        print("   python main.py analyze   # Analyze data only")
        print("   python main.py compare   # Compare different models")
        print("   python main.py help      # Show detailed help")