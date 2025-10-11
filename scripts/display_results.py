#!/usr/bin/env python3
"""
Display training results in a user-friendly format
"""

import os
import sys
import numpy as np
import json

# Change to project root directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

def display_results():
    print("🎯 YOUR EMOTION RECOGNITION TRAINING RESULTS")
    print("=" * 60)
    
    # Load training history
    try:
        history = np.load('outputs/experiment_20251010_145932/training_history.npz')
        
        print("📈 TRAINING PROGRESS:")
        print(f"   • Epochs completed: {len(history['accuracy'])}")
        print(f"   • Final training accuracy: {history['accuracy'][-1]:.4f} ({history['accuracy'][-1]*100:.2f}%)")
        print(f"   • Final validation accuracy: {history['val_accuracy'][-1]:.4f} ({history['val_accuracy'][-1]*100:.2f}%)")
        print(f"   • Best validation accuracy: {max(history['val_accuracy']):.4f} ({max(history['val_accuracy'])*100:.2f}%)")
        print()
    except Exception as e:
        print(f"❌ Could not load training history: {e}")
    
    # Load evaluation results
    try:
        evaluation = np.load('outputs/experiment_20251010_145932/evaluation_results.npz')
        
        print("🎯 FINAL TEST RESULTS:")
        print(f"   • Test accuracy: {evaluation['test_accuracy']:.4f} ({evaluation['test_accuracy']*100:.2f}%)")
        if 'test_f1' in evaluation:
            print(f"   • F1-score: {evaluation['test_f1']:.4f}")
        print()
    except Exception as e:
        print(f"❌ Could not load evaluation results: {e}")
    
    # Load configuration
    try:
        with open('outputs/experiment_20251010_145932/config.json', 'r') as f:
            config = json.load(f)
        
        print("⚙️ MODEL CONFIGURATION:")
        print(f"   • Model type: {config['model']['model_type']}")
        print(f"   • Epochs: {config['training']['epochs']}")
        print(f"   • Batch size: {config['training']['batch_size']}")
        print(f"   • Learning rate: {config['training']['learning_rate']}")
        print(f"   • Image size: {config['data']['target_size']}")
        print()
    except Exception as e:
        print(f"❌ Could not load configuration: {e}")
    
    print("📁 SAVED FILES:")
    print("   • Model: models/emotion_model_final.h5")
    print("   • Results: outputs/experiment_20251010_145932/")
    print()
    print("💡 NEXT STEPS:")
    print("   • Use your model: python run.py app")
    print("   • View detailed analysis: python view_results.py")
    print("   • Improve accuracy: python run.py full")

if __name__ == "__main__":
    display_results()