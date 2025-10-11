#!/usr/bin/env python3
"""
Simple runner script for Emotion Recognition project.
Fixes encoding issues and provides easy command-line access.
"""

import os
import sys
import locale

# Set proper encoding for Windows
if sys.platform.startswith('win'):
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    # Set console to UTF-8 if possible
    try:
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.detach())
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.detach())
    except:
        pass

# Import main module
import main

def run_quick_start():
    """Run quick start with proper encoding"""
    print("🚀 Starting Emotion Recognition Training (Quick Start)")
    print("=" * 60)
    try:
        return main.quick_start()
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return None

def run_full_training():
    """Run full training with proper encoding"""
    print("🎯 Starting Full Emotion Recognition Training")
    print("=" * 60)
    try:
        return main.full_training()
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return None

def launch_apps():
    """Launch emotion detection apps"""
    print("🎭 Launching Emotion Detection Apps")
    print("=" * 60)
    try:
        return main.launch_emotion_app()
    except Exception as e:
        print(f"❌ Error launching apps: {e}")
        return None

def analyze_data():
    """Analyze data only"""
    print("📊 Data Analysis Only")
    print("=" * 60)
    try:
        return main.analyze_data_only()
    except Exception as e:
        print(f"❌ Error analyzing data: {e}")
        return None

def compare_models():
    """Compare different models"""
    print("📊 Comparing Model Architectures")
    print("=" * 60)
    try:
        return main.compare_models()
    except Exception as e:
        print(f"❌ Error comparing models: {e}")
        return None

def view_results():
    """View latest training results"""
    print("🎯 Latest Training Results")
    print("=" * 60)
    try:
        # Import and run the results viewer
        import subprocess
        subprocess.run([sys.executable, "scripts/show_results.py"])
    except Exception as e:
        print(f"❌ Error viewing results: {e}")
        print("💡 Try running: python scripts/show_results.py")

def view_detailed_results():
    """View detailed results with interactive menu"""
    print("🔍 Detailed Results Viewer")
    print("=" * 60)
    try:
        import subprocess
        subprocess.run([sys.executable, "scripts/view_results.py"])
    except Exception as e:
        print(f"❌ Error launching detailed viewer: {e}")
        print("💡 Try running: python scripts/view_results.py")

def show_help():
    """Show help information"""
    print("🎓 Emotion Recognition - Command Line Interface")
    print("=" * 60)
    print("Usage: python run.py [command]")
    print()
    print("Training Commands:")
    print("  quick     - Fast training with development settings")
    print("  full      - Complete training with production settings") 
    print("  analyze   - Load and analyze data without training")
    print("  compare   - Compare different model architectures")
    print()
    print("Application Commands:")
    print("  app       - Launch emotion detection applications")
    print()
    print("Results Commands:")
    print("  results   - View latest training results summary")
    print("  history   - View detailed training history and plots")
    print()
    print("Other Commands:")
    print("  help      - Show this help message")
    print()
    print("Examples:")
    print("  python run.py quick     # Train a model quickly")
    print("  python run.py results   # View your latest results")
    print("  python run.py history   # View detailed training history")
    print("  python run.py app       # Launch the emotion detection apps")
    print()
    print("💡 If no command is provided, quick training will start automatically.")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "quick":
            run_quick_start()
        elif command == "full":
            run_full_training()
        elif command == "app":
            launch_apps()
        elif command == "analyze":
            analyze_data()
        elif command == "compare":
            compare_models()
        elif command == "results":
            view_results()
        elif command == "history":
            view_detailed_results()
        elif command == "help":
            show_help()
        else:
            print(f"❌ Unknown command: {command}")
            print("Run 'python run.py help' for available commands")
    else:
        # Default action - run quick start
        print("No command specified. Running quick start...")
        print()
        run_quick_start()