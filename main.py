#!/usr/bin/env python3
"""
Unified Main Entry Point for Emotion Recognition Project
Central command hub for all training, analysis, and application functionality.
"""

import sys
import os
import argparse
import subprocess

# Set encoding for Windows
if sys.platform.startswith('win'):
    os.environ['PYTHONIOENCODING'] = 'utf-8'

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
    """Quick start function for immediate training (5 epochs)"""
    print("Starting Emotion Recognition Training (Quick Start)")
    print("=" * 60)
    print("Configuration: 5 epochs for development/testing")
    print("Time: 5-10 minutes")
    print("Expected accuracy: 40-50%")
    print("=" * 60)
    
    # Use development config for faster training
    config = get_development_config()
    print("Using development configuration for faster training...")
    print_config()
    
    # Run the complete pipeline
    return run_training_pipeline()

def full_training():
    """Full training with production settings (100 epochs with early stopping)"""
    print("Starting Full Emotion Recognition Training")
    print("=" * 60)
    print("Configuration: 100 epochs with early stopping")
    print("Time: 2-4 hours (with early stopping)")
    print("Expected accuracy: 80-85%")
    print("=" * 60)
    
    # Use production config for best results
    config = get_production_config()
    print("Using production configuration for best results...")
    print_config()
    
    # Run the complete pipeline
    return run_training_pipeline()

def production_training():
    """Balanced production training (50 epochs)"""
    print("Starting Production Training")
    print("=" * 60)
    print("Configuration: 50 epochs (balanced)")
    print("Time: 1-2 hours")
    print("Expected accuracy: 70-80%")
    print("=" * 60)
    
    try:
        # Import production config from improved directory
        from config import get_production_config, print_config
        from train_emotion_model import main as train_pipeline
        
        # Get production configuration
        config = get_production_config()
        print("Using production configuration:")
        print_config()
        
        print("\nStarting training pipeline...")
        result = train_pipeline()
        
        if result:
            print("\nProduction training completed successfully!")
            return True
        else:
            print("\nProduction training failed")
            return False
            
    except Exception as e:
        print(f"Error during production training: {e}")
        return False

def show_results():
    """Show quick summary of latest training results"""
    print("Latest Training Results")
    print("=" * 50)
    
    try:
        # Import the results functionality
        import json
        import numpy as np
        import glob
        
        # Find the latest experiment
        outputs_dir = "outputs"
        if not os.path.exists(outputs_dir):
            print("No outputs directory found")
            return
        
        experiments = glob.glob(os.path.join(outputs_dir, "experiment_*"))
        if not experiments:
            print("No experiment results found")
            return
        
        latest_exp = max(experiments, key=os.path.getctime)
        exp_name = os.path.basename(latest_exp)
        
        print(f"Experiment: {exp_name}")
        
        # Load and display results
        # Load training history
        history_path = os.path.join(latest_exp, 'training_history.npz')
        if os.path.exists(history_path):
            history = np.load(history_path)
            
            final_epoch = len(history['accuracy'])
            final_train_acc = history['accuracy'][-1]
            final_val_acc = history['val_accuracy'][-1]
            best_val_acc = max(history['val_accuracy'])
            best_epoch = list(history['val_accuracy']).index(best_val_acc) + 1
            
            print(f"\nTraining Progress:")
            print(f"   • Total Epochs: {final_epoch}")
            print(f"   • Final Training Accuracy: {final_train_acc:.2%}")
            print(f"   • Final Validation Accuracy: {final_val_acc:.2%}")
            print(f"   • Best Validation Accuracy: {best_val_acc:.2%} (epoch {best_epoch})")
        
        # Load evaluation results
        eval_path = os.path.join(latest_exp, 'evaluation_results.npz')
        if os.path.exists(eval_path):
            evaluation = np.load(eval_path)
            
            print(f"\nFinal Test Results:")
            if 'test_accuracy' in evaluation:
                print(f"   • Test Accuracy: {evaluation['test_accuracy']:.2%}")
            if 'macro_f1' in evaluation:
                print(f"   • Macro F1-Score: {evaluation['macro_f1']:.4f}")
            if 'weighted_f1' in evaluation:
                print(f"   • Weighted F1-Score: {evaluation['weighted_f1']:.4f}")
        
        print(f"\nFiles:")
        print(f"   • Results: {latest_exp}")
        print(f"   • Model: models/emotion_model_final.h5")
        
        print(f"\nTo view detailed analysis, run: python main.py --results-detailed")
        
    except Exception as e:
        print(f"Error loading results: {e}")

def show_detailed_results():
    """Launch detailed results analysis"""
    print("Launching detailed results analysis...")
    try:
        subprocess.run([sys.executable, "scripts/results.py", "--detailed"])
    except Exception as e:
        print(f"Error launching detailed results: {e}")
        print("Try running: python scripts/results.py --detailed")

def show_interactive_results():
    """Launch interactive results browser"""
    print("Launching interactive results browser...")
    try:
        subprocess.run([sys.executable, "scripts/results.py", "--interactive"])
    except Exception as e:
        print(f"Error launching interactive results: {e}")
        print("Try running: python scripts/results.py --interactive")

def compare_experiments():
    """Compare all experiments"""
    print("Comparing all experiments...")
    try:
        subprocess.run([sys.executable, "scripts/results.py", "--compare"])
    except Exception as e:
        print(f"Error launching comparison: {e}")
        print("Try running: python scripts/results.py --compare")
    """Run a custom experiment with specified parameters"""
def custom_experiment(model_type='custom', epochs=30, batch_size=32, target_size=(64, 64)):
    """Run a custom experiment with specified parameters"""
    print(f"Starting Custom Experiment: {model_type} model")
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
    print("Comparing Model Architectures")
    print("=" * 60)
    
    results = {}
    
    # Test custom CNN
    print("\n1. Testing Custom CNN...")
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
    print("\n2. Testing Transfer Learning...")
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
    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)
    for model_name, accuracy in results.items():
        print(f"{model_name.replace('_', ' ').title()}: {accuracy:.4f}")
    
    best_model = max(results, key=results.get)
    print(f"\nBest Model: {best_model.replace('_', ' ').title()}")
    
    return results

def analyze_data_only():
    """Load and analyze the data without training"""
    print("Data Analysis Only")
    print("=" * 60)
    
    # Load data using improved loader
    data = convert_data_improved()
    
    if data is None:
        print("Failed to load data!")
        return None
    
    print("Data loaded successfully!")
    print(f"Training samples: {data['X_train'].shape[0]}")
    print(f"Validation samples: {data['X_val'].shape[0]}")
    print(f"Test samples: {data['X_test'].shape[0]}")
    print(f"Classes: {data['classes']}")
    print(f"Input shape: {data['X_train'].shape[1:]}")
    print(f"Class weights: {data['class_weights']}")
    
    return data

def launch_desktop_app():
    """Launch the desktop emotion detection application"""
    print("Launching Desktop Application...")
    try:
        subprocess.run([sys.executable, "run.py", "--desktop-app"])
    except Exception as e:
        print(f"Error launching desktop app: {e}")
        print("Try running: python run.py --desktop-app")

def launch_web_app():
    """Launch the web-based emotion detection application"""
    print("Launching Web Application...")
    try:
        subprocess.run([sys.executable, "run.py", "--streamlit-app"])
    except Exception as e:
        print(f"Error launching web app: {e}")
        print("Try running: python run.py --streamlit-app")

def launch_training_menu():
    """Launch interactive training menu"""
    print("Launching Training Menu...")
    try:
        subprocess.run([sys.executable, "scripts/training.py", "--interactive"])
    except Exception as e:
        print(f"Error launching training menu: {e}")
        print("Try running: python scripts/training.py --interactive")

def launch_main_menu():
    """Launch the main launcher menu"""
    print("Launching Main Menu...")
    try:
        subprocess.run([sys.executable, "scripts/launcher.py"])
    except Exception as e:
        print(f"Error launching main menu: {e}")
        print("Try running: python scripts/launcher.py")

def show_help():
    """Show comprehensive help for all available commands"""
    print("Emotion Recognition - Unified Command Center")
    print("=" * 60)
    print("TRAINING COMMANDS:")
    print("  --quick              Quick training (5 epochs, ~10 minutes)")
    print("  --full               Full training (100 epochs with early stopping)")
    print("  --production         Production training (50 epochs, balanced)")
    print("  --training-menu      Interactive training menu")
    print()
    print("RESULTS COMMANDS:")
    print("  --results            Show latest results summary")
    print("  --results-detailed   Detailed analysis with plots") 
    print("  --results-interactive Interactive results browser")
    print("  --compare            Compare all experiments")
    print()
    print("APPLICATION COMMANDS:")
    print("  --desktop-app        Launch desktop emotion detection GUI")
    print("  --web-app            Launch web-based emotion detection")
    print("  --main-menu          Launch main menu system")
    print()
    print("ANALYSIS COMMANDS:")
    print("  --analyze-data       Analyze dataset without training")
    print("  --compare-models     Compare different model architectures")
    print("  --custom-experiment  Run custom training experiment")
    print()
    print("LEGACY FUNCTION SUPPORT:")
    print("  When run without arguments, supports calling functions directly:")
    print("  >>> quick_start()          # Quick training")
    print("  >>> full_training()        # Full training")
    print("  >>> show_results()         # View results")
    print("  >>> launch_desktop_app()   # Desktop app")
    print()
    print("EXAMPLES:")
    print("  python main.py --quick                    # Quick training")
    print("  python main.py --full                     # Best results")
    print("  python main.py --results                  # View results")
    print("  python main.py --desktop-app              # Use trained model")
    print("  python main.py --training-menu            # Interactive training")
    print()
    print("SIMPLIFIED STRUCTURE:")
    print("  main.py              # This unified command center")
    print("  scripts/training.py  # Advanced training options")
    print("  scripts/results.py   # Advanced results analysis") 
    print("  scripts/launcher.py  # Menu-based interface")

def main():
    """Main function with comprehensive argument parsing"""
    parser = argparse.ArgumentParser(
        description='Emotion Recognition - Unified Command Center',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python main.py --quick              # Quick 5-epoch training
  python main.py --full               # Full training with early stopping  
  python main.py --results            # View latest results
  python main.py --desktop-app        # Launch desktop application
  python main.py --training-menu      # Interactive training menu
        '''
    )
    
    # Training arguments
    training_group = parser.add_argument_group('Training Commands')
    training_group.add_argument('--quick', action='store_true', help='Quick training (5 epochs)')
    training_group.add_argument('--full', action='store_true', help='Full training (100 epochs with early stopping)')
    training_group.add_argument('--production', action='store_true', help='Production training (50 epochs)')
    training_group.add_argument('--training-menu', action='store_true', help='Interactive training menu')
    
    # Results arguments
    results_group = parser.add_argument_group('Results Commands')
    results_group.add_argument('--results', action='store_true', help='Show latest results summary')
    results_group.add_argument('--results-detailed', action='store_true', help='Detailed results analysis')
    results_group.add_argument('--results-interactive', action='store_true', help='Interactive results browser')
    results_group.add_argument('--compare', action='store_true', help='Compare all experiments')
    
    # Application arguments
    app_group = parser.add_argument_group('Application Commands')
    app_group.add_argument('--desktop-app', action='store_true', help='Launch desktop emotion detection')
    app_group.add_argument('--web-app', action='store_true', help='Launch web emotion detection')
    app_group.add_argument('--main-menu', action='store_true', help='Launch main menu system')
    
    # Analysis arguments
    analysis_group = parser.add_argument_group('Analysis Commands')
    analysis_group.add_argument('--analyze-data', action='store_true', help='Analyze dataset without training')
    analysis_group.add_argument('--compare-models', action='store_true', help='Compare model architectures')
    analysis_group.add_argument('--custom-experiment', action='store_true', help='Run custom experiment')
    
    args = parser.parse_args()
    
    # If no arguments provided, show interactive help
    if not any(vars(args).values()):
        print("Emotion Facial Recognition - Unified Command Center")
        print("=" * 60)
        show_help()
        print("\nTo get started quickly, try:")
        print("  python main.py --quick        # Quick training")
        print("  python main.py --results      # View results") 
        print("  python main.py --desktop-app  # Use trained model")
        print("\nOr call functions directly in interactive mode:")
        print("  >>> quick_start()")
        print("  >>> show_results()")
        return
    
    # Execute based on arguments
    try:
        if args.quick:
            print("Running quick training...")
            quick_start()
            
        elif args.full:
            print("Running full training...")
            full_training()
            
        elif args.production:
            print("Running production training...")
            production_training()
            
        elif args.training_menu:
            launch_training_menu()
            
        elif args.results:
            show_results()
            
        elif args.results_detailed:
            show_detailed_results()
            
        elif args.results_interactive:
            show_interactive_results()
            
        elif args.compare:
            compare_experiments()
            
        elif args.desktop_app:
            launch_desktop_app()
            
        elif args.web_app:
            launch_web_app()
            
        elif args.main_menu:
            launch_main_menu()
            
        elif args.analyze_data:
            analyze_data_only()
            
        elif args.compare_models:
            compare_models()
            
        elif args.custom_experiment:
            print("Running custom experiment with default parameters...")
            custom_experiment()
            
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
    except Exception as e:
        print(f"Error: {e}")
        print("For help, run: python main.py --help")

if __name__ == "__main__":
    main()