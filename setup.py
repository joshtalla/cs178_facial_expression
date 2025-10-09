#!/usr/bin/env python3
"""
Setup script for the Emotion Recognition project.
This script helps you get started quickly with the improved implementation.
"""

import os
import sys
import subprocess
import platform

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    
    try:
        # Try to install from the improved directory first
        improved_req = os.path.join("improved", "requirements.txt")
        if os.path.exists(improved_req):
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", improved_req])
        else:
            # Fallback to main requirements
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        
        print("✅ Packages installed successfully!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install packages: {e}")
        return False

def check_gpu():
    """Check if GPU is available"""
    print("🔍 Checking GPU availability...")
    
    try:
        import tensorflow as tf
        
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✅ GPU(s) detected: {len(gpus)}")
            for i, gpu in enumerate(gpus):
                print(f"   GPU {i}: {gpu.name}")
            return True
        else:
            print("⚠️  No GPU detected. Training will use CPU (slower).")
            return False
            
    except ImportError:
        print("⚠️  TensorFlow not installed. Cannot check GPU status.")
        return False

def create_directories():
    """Create necessary directories"""
    print("📁 Creating project directories...")
    
    directories = ['outputs', 'models', 'logs']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"   Created: {directory}/")
        else:
            print(f"   Exists: {directory}/")
    
    print("✅ Directories ready!")

def check_data():
    """Check if data files exist"""
    print("📊 Checking data files...")
    
    data_files = [
        "data/legend.csv",
        "images"
    ]
    
    all_exist = True
    for file_path in data_files:
        if os.path.exists(file_path):
            if os.path.isdir(file_path):
                # Count files in images directory
                image_count = len([f for f in os.listdir(file_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                print(f"   ✅ {file_path}/ ({image_count} images)")
            else:
                print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path} (missing)")
            all_exist = False
    
    return all_exist

def show_next_steps():
    """Show what to do next"""
    print("\\n" + "="*60)
    print("🎯 SETUP COMPLETE - NEXT STEPS")
    print("="*60)
    
    print("\\n1. 🚀 Quick Start (recommended for testing):")
    print("   python main.py")
    print("   >>> quick_start()")
    
    print("\\n2. 🎯 Full Training (best results):")
    print("   python main.py") 
    print("   >>> full_training()")
    
    print("\\n3. 🧪 Custom Experiment:")
    print("   python main.py")
    print("   >>> custom_experiment(model_type='transfer', epochs=30)")
    
    print("\\n4. 📊 Data Analysis Only:")
    print("   python main.py")
    print("   >>> analyze_data_only()")
    
    print("\\n5. 🔬 Compare Models:")
    print("   python main.py")
    print("   >>> compare_models()")
    
    print("\\n💡 Pro Tips:")
    print("   - Use 'transfer' model type for better accuracy")
    print("   - Start with quick_start() to verify everything works")
    print("   - Check outputs/ directory for experiment results")
    print("   - Modify improved/config.py for custom settings")

def main():
    """Main setup function"""
    print("🎭 Emotion Recognition - Project Setup")
    print("="*60)
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.system()} {platform.release()}")
    print()
    
    # Check if we're in the right directory
    if not os.path.exists("data") or not os.path.exists("images"):
        print("❌ Error: Please run this script from the project root directory")
        print("   Expected to find 'data/' and 'images/' directories")
        return False
    
    success = True
    
    # 1. Install requirements
    if not install_requirements():
        success = False
    
    print()
    
    # 2. Create directories
    create_directories()
    
    print()
    
    # 3. Check GPU
    has_gpu = check_gpu()
    
    print()
    
    # 4. Check data
    has_data = check_data()
    
    print()
    
    # 5. Summary
    if success and has_data:
        print("✅ Setup completed successfully!")
        if not has_gpu:
            print("⚠️  Note: No GPU detected. Training will be slower but still work.")
    else:
        print("⚠️  Setup completed with warnings.")
        if not has_data:
            print("   - Make sure data files are in the correct locations")
        if not success:
            print("   - Check package installation errors above")
    
    # 6. Show next steps
    show_next_steps()
    
    return success

if __name__ == "__main__":
    main()