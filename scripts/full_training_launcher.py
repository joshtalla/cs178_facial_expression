#!/usr/bin/env python3
"""
Full Training Launcher - Production Settings
Runs emotion recognition training with 50 epochs for best accuracy
"""

import os
import sys
import subprocess

def run_full_training():
    """Run full training using the main.py interface"""
    
    print("🎯 FULL TRAINING - PRODUCTION SETTINGS")
    print("=" * 60)
    print("⚙️ Configuration:")
    print("   • Epochs: 50 (vs 5 in quick mode)")
    print("   • Batch size: Optimized for production")
    print("   • Learning rate: Production schedule")
    print("   • Early stopping: Enabled")
    print("   • Model checkpointing: Best model saved")
    print()
    print("📈 Expected Results:")
    print("   • Accuracy: 65-75% (vs 42% from quick mode)")
    print("   • Training time: 7-8 hours")
    print("   • Better generalization")
    print()
    print("📁 Outputs:")
    print("   • Best model: models/emotion_model_final.h5")
    print("   • Results: outputs/experiment_YYYYMMDD_HHMMSS/")
    print("   • Training history: Saved automatically")
    print()
    
    # Confirm before starting long training
    response = input("🚀 Start full training? This will take 7-8 hours (y/n): ").lower().strip()
    
    if response not in ['y', 'yes']:
        print("❌ Training cancelled.")
        return
    
    print("\n🎯 Starting full training with production settings...")
    print("💡 You can monitor progress and interrupt safely with Ctrl+C")
    print("=" * 60)
    
    try:
        # Use Python subprocess to run the training
        # This avoids import issues and provides clean output
        cmd = [sys.executable, "-c", '''
import sys
import os

# Set up paths
project_root = os.getcwd()
sys.path.insert(0, os.path.join(project_root, "improved"))

# Import and run
try:
    import main
    print("✅ Starting full_training()...")
    result = main.full_training()
    if result:
        print("✅ Full training completed successfully!")
    else:
        print("❌ Training failed")
except Exception as e:
    print(f"❌ Error: {e}")
''']
        
        # Run the training
        result = subprocess.run(cmd, cwd=os.getcwd())
        
        if result.returncode == 0:
            print("\n🎉 Full training completed!")
            print("📊 Check your results with: python run.py results")
        else:
            print("\n❌ Training failed or was interrupted")
            
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
        print("💡 Partial results may be saved in outputs/ directory")
    except Exception as e:
        print(f"\n❌ Error starting training: {e}")

if __name__ == "__main__":
    # Change to project root
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(script_dir)
    
    run_full_training()