#!/usr/bin/env python3
"""
Unified Training Script for Emotion Recognition
Combines quick start, full training, and production training in one script.
"""

import os
import sys
import argparse

# Set encoding for Windows
if sys.platform.startswith('win'):
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# Change to project root directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# Add project root to Python path
sys.path.insert(0, project_root)

def show_training_info(training_type):
    """Display training configuration information"""
    print(f"Training Configuration: {training_type.upper()}")
    print("=" * 60)
    
    if training_type == "quick":
        print("Configuration:")
        print("   • Epochs: 5 (development/testing)")
        print("   • Purpose: Quick validation and testing")
        print("   • Time: 5-10 minutes")
        print("   • Expected accuracy: 40-50%")
        
    elif training_type == "full":
        print("Configuration:")
        print("   • Epochs: 100 (production with early stopping)")
        print("   • Purpose: Best possible accuracy")
        print("   • Time: 2-4 hours (with early stopping)")
        print("   • Expected accuracy: 80-85%")
        
    elif training_type == "production":
        print("Configuration:")
        print("   • Epochs: 50 (balanced production)")
        print("   • Purpose: Good accuracy in reasonable time")
        print("   • Time: 1-2 hours")
        print("   • Expected accuracy: 70-80%")
    
    print()
    print("Features:")
    print("   • Data augmentation: Enabled")
    print("   • Class weights: Auto-balanced")
    print("   • Early stopping: Enabled")
    print("   • Model checkpointing: Best model saved")
    print("   • Comprehensive evaluation: Full metrics")
    print("=" * 60)

def run_quick_training():
    """Run quick 5-epoch training for development/testing"""
    show_training_info("quick")
    
    response = input("Start quick training (5 epochs)? (y/n): ").lower().strip()
    if response not in ['y', 'yes']:
        print("Training cancelled.")
        return False
    
    print("\nStarting quick training...")
    print("Loading modules...")
    
    try:
        import main
        print("Starting quick_start() function...")
        result = main.quick_start()
        
        if result:
            print("\nQuick training completed successfully!")
            print("Check the 'outputs' directory for results")
            print("Run 'python scripts/results.py' to view detailed results")
            print("Run 'python run.py --desktop-app' to test your model")
            return True
        else:
            print("\nQuick training failed")
            return False
            
    except Exception as e:
        print(f"Error during quick training: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you're in the project root directory")
        print("2. Try running: python main.py")
        print("3. Check requirements: pip install -r requirements.txt")
        return False

def run_full_training():
    """Run full 100-epoch training with early stopping for best results"""
    show_training_info("full")
    
    response = input("Start full training (up to 100 epochs with early stopping)? (y/n): ").lower().strip()
    if response not in ['y', 'yes']:
        print("Training cancelled.")
        return False
    
    print("\nStarting full training...")
    print("This will automatically stop early if the model stops improving")
    print("Press Ctrl+C to interrupt safely if needed")
    print("Loading modules...")
    
    try:
        import main
        print("Starting full_training() function...")
        result = main.full_training()
        
        if result:
            print("\nFull training completed successfully!")
            print("This should achieve 80-85% accuracy")
            print("Check the 'outputs' directory for detailed results")
            print("Run 'python scripts/results.py' to view comprehensive analysis")
            return True
        else:
            print("\nFull training failed")
            return False
            
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        print("Partial results may be saved in outputs/ directory")
        return False
    except Exception as e:
        print(f"Error during full training: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you have enough disk space (2GB+)")
        print("2. Check memory usage (8GB+ RAM recommended)")
        print("3. Try running: python main.py --full")
        return False

def run_production_training():
    """Run 50-epoch production training"""
    show_training_info("production")
    
    response = input("Start production training (50 epochs)? (y/n): ").lower().strip()
    if response not in ['y', 'yes']:
        print("Training cancelled.")
        return False
    
    print("\nStarting production training...")
    print("Loading modules...")
    
    try:
        # Change to improved directory and import training functions
        improved_dir = os.path.join(project_root, 'improved')
        sys.path.insert(0, improved_dir)
        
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
            print("Check the 'outputs' directory for results")
            print("Run 'python scripts/results.py' to view analysis")
            return True
        else:
            print("\nProduction training failed")
            return False
            
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        print("Partial results may be saved in outputs/ directory")
        return False
    except Exception as e:
        print(f"Error during production training: {e}")
        return False

def run_interactive_menu():
    """Interactive menu for choosing training type"""
    while True:
        print("\nEmotion Recognition Training")
        print("=" * 40)
        print("1. Quick Training (5 epochs, ~10 minutes)")
        print("2. Full Training (100 epochs with early stopping, best results)")
        print("3. Production Training (50 epochs, balanced)")
        print("4. View Previous Results")
        print("5. Help")
        print("6. Exit")
        print("=" * 40)
        
        try:
            choice = input("Select option (1-6): ").strip()
            
            if choice == '1':
                run_quick_training()
            elif choice == '2':
                run_full_training()
            elif choice == '3':
                run_production_training()
            elif choice == '4':
                print("Launching results viewer...")
                try:
                    import subprocess
                    subprocess.run([sys.executable, "scripts/results.py"])
                except Exception as e:
                    print(f"Error launching results viewer: {e}")
            elif choice == '5':
                show_help()
            elif choice == '6':
                print("Goodbye!")
                break
            else:
                print("Invalid choice. Please select 1-6.")
                
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

def show_help():
    """Display help information"""
    print("\nTraining Help")
    print("=" * 50)
    print("Quick Training:")
    print("  - Use for development and testing")
    print("  - Fast execution (~10 minutes)")
    print("  - Good for verifying setup works")
    print()
    print("Full Training:")
    print("  - Use for best possible results")
    print("  - Automatic early stopping")
    print("  - Achieves 80-85% accuracy")
    print("  - Recommended for production models")
    print()
    print("Production Training:")
    print("  - Balanced between time and accuracy")
    print("  - Fixed 50 epochs")
    print("  - Good for most use cases")
    print()
    print("Command Line Usage:")
    print("  python scripts/training.py --quick")
    print("  python scripts/training.py --full")
    print("  python scripts/training.py --production")
    print("  python scripts/training.py --interactive")

def main():
    """Main function with command line argument support"""
    parser = argparse.ArgumentParser(description='Emotion Recognition Training Script')
    parser.add_argument('--quick', action='store_true', help='Run quick 5-epoch training')
    parser.add_argument('--full', action='store_true', help='Run full training with early stopping')
    parser.add_argument('--production', action='store_true', help='Run 50-epoch production training')
    parser.add_argument('--interactive', action='store_true', help='Run interactive menu')
    parser.add_argument('--help-training', action='store_true', help='Show detailed training help')
    
    args = parser.parse_args()
    
    # If no arguments provided, run interactive menu
    if not any(vars(args).values()):
        run_interactive_menu()
        return
    
    if args.help_training:
        show_help()
    elif args.quick:
        run_quick_training()
    elif args.full:
        run_full_training()
    elif args.production:
        run_production_training()
    elif args.interactive:
        run_interactive_menu()
    else:
        print("No valid option selected. Use --help for usage information.")

if __name__ == "__main__":
    main()