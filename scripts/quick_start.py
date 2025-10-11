#!/usr/bin/env python3
"""
Quick Start script for Emotion Recognition Training
Run this to quickly train an emotion recognition model.
"""

import os
import sys

# Set encoding for Windows
if sys.platform.startswith('win'):
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# Change to project directory
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(script_dir)

# Add the project root to Python path
sys.path.insert(0, script_dir)

# Import and run quick_start
try:
    import main
    print("🚀 Starting Quick Training...")
    print("=" * 50)
    result = main.quick_start()
    
    if result:
        print("\\n✅ Training completed successfully!")
        print("📁 Check the 'outputs' directory for results")
        print("🎭 Run 'python run.py app' to use your trained model")
    else:
        print("\\n❌ Training failed")
        
except Exception as e:
    print(f"❌ Error: {e}")
    print("\\n💡 Try running: python run.py quick")
    
input("\\nPress Enter to exit...")