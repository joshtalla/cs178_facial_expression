#!/usr/bin/env python3
"""
Simple Full Training - No Complications
Direct approach to run 50-epoch training
"""

import os
import sys

# Get the absolute path to the project directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = script_dir  # We're already in the project root
improved_dir = os.path.join(project_dir, 'improved')

# Change to project directory
os.chdir(project_dir)

# Add improved directory to Python path
if improved_dir not in sys.path:
    sys.path.insert(0, improved_dir)

print("🎯 FULL TRAINING - 50 EPOCHS")
print("=" * 50)
print("📈 Expected: 65-75% accuracy (vs 42% from quick)")
print("⏱️ Time: 7-8 hours")
print("💾 Auto-saves best model")
print("=" * 50)

# Simple confirmation
start = input("\n🚀 Start full training? (y/n): ")
if start.lower() not in ['y', 'yes']:
    print("Cancelled.")
    exit()

print("\n⏳ Loading modules...")
print(f"📁 Project directory: {project_dir}")
print(f"📁 Improved directory: {improved_dir}")
print(f"🐍 Python path includes: {improved_dir}")

try:
    # Test import first
    print("🔍 Testing imports...")
    
    # Import configuration
    print("   - Importing config...")
    from config import get_production_config, print_config
    print("   ✅ Config imported successfully")
    
    # Get production config
    config = get_production_config()
    print(f"   ✅ Config loaded: {config['training'].epochs} epochs")
    
    # Import training function
    print("   - Importing training module...")
    from train_emotion_model import main as train
    print("   ✅ Training module imported successfully")
    
    print("\n🚀 Starting training with production settings...")
    print("� Configuration:")
    print_config()
    print("\n�💡 Press Ctrl+C to stop safely")
    print("=" * 50)
    
    # Run training
    result = train()
    
    if result:
        print("\n🎉 SUCCESS! Full training completed!")
        print("📊 View results: python run.py results")
        print("🎭 Use model: python run.py app")
    else:
        print("\n❌ Training failed")
        
except ImportError as e:
    print(f"\n❌ Import Error: {e}")
    print(f"🔍 Current directory: {os.getcwd()}")
    print(f"🔍 Python path: {sys.path[:3]}...")
    print(f"🔍 Files in improved/: {os.listdir(improved_dir) if os.path.exists(improved_dir) else 'Directory not found'}")
    print("\n💡 Try running from project root directory")
except KeyboardInterrupt:
    print("\n⏹️ Training stopped by user")
    print("💾 Partial results may be saved")
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
    
input("\nPress Enter to exit...")