#!/usr/bin/env python3
"""
Direct Full Training Script
Bypasses potential import issues and runs full training directly
"""

import os
import sys

# Set working directory
project_root = os.path.dirname(os.path.abspath(__file__))
os.chdir(project_root)

# Add improved directory to path
improved_dir = os.path.join(project_root, 'improved')
sys.path.insert(0, improved_dir)

print("🎯 Starting Full Training (Production Settings)")
print("=" * 60)
print("⚙️ Configuration: 50 epochs, production batch size")
print("📈 Expected accuracy improvement: 42% → 65-75%")
print("⏱️ Estimated time: 7-8 hours")
print("=" * 60)

try:
    # Import the training configuration functions
    from config import get_production_config, print_config
    
    # Get production configuration
    config = get_production_config()
    print("✅ Using production configuration:")
    print_config()
    
    print("\n🚀 Starting training pipeline...")
    
    # Import and run the training
    from train_emotion_model import main as run_training_pipeline
    
    # Run the complete training pipeline
    model, results, history = run_training_pipeline()
    
    if results:
        print(f"\n✅ Training completed successfully!")
        print(f"📊 Final test accuracy: {results.get('accuracy', 'N/A'):.4f}")
        print(f"📁 Model saved to: models/emotion_model_final.h5")
        print(f"📈 Results saved to: outputs/")
        print(f"\n🎭 Ready to use your improved model!")
        print(f"💡 Run: python run.py app")
    else:
        print("\n❌ Training failed or was interrupted")
        
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("💡 Make sure you're in the project root directory")
except KeyboardInterrupt:
    print("\n⏹️ Training interrupted by user")
except Exception as e:
    print(f"❌ Error during training: {e}")
    print("💡 Check logs for more details")

input("\nPress Enter to continue...")