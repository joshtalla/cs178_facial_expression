#!/usr/bin/env python3
"""
Quick Results Summary - View your latest training results
"""

import os
import sys
import json
import numpy as np

# Set encoding for Windows
if sys.platform.startswith('win'):
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# Change to project root directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

def show_latest_results():
    """Show summary of the latest experiment results"""
    
    # Find the latest experiment
    outputs_dir = "outputs"
    if not os.path.exists(outputs_dir):
        print("❌ No outputs directory found")
        return
    
    import glob
    experiments = glob.glob(os.path.join(outputs_dir, "experiment_*"))
    if not experiments:
        print("❌ No experiment results found")
        return
    
    latest_exp = max(experiments, key=os.path.getctime)
    exp_name = os.path.basename(latest_exp)
    
    print("🎯 LATEST TRAINING RESULTS")
    print("=" * 50)
    print(f"📁 Experiment: {exp_name}")
    
    # Load and display results
    try:
        # Load training history
        history_path = os.path.join(latest_exp, 'training_history.npz')
        if os.path.exists(history_path):
            history = np.load(history_path)
            
            final_epoch = len(history['accuracy'])
            final_train_acc = history['accuracy'][-1]
            final_val_acc = history['val_accuracy'][-1]
            best_val_acc = max(history['val_accuracy'])
            best_epoch = list(history['val_accuracy']).index(best_val_acc) + 1
            
            print(f"📈 Training Progress:")
            print(f"   • Total Epochs: {final_epoch}")
            print(f"   • Final Training Accuracy: {final_train_acc:.4f} ({final_train_acc*100:.2f}%)")
            print(f"   • Final Validation Accuracy: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)")
            print(f"   • Best Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%) at epoch {best_epoch}")
        
        # Load evaluation results
        eval_path = os.path.join(latest_exp, 'evaluation_results.npz')
        if os.path.exists(eval_path):
            evaluation = np.load(eval_path)
            
            print(f"🎯 Final Test Results:")
            print(f"   • Test Accuracy: {evaluation['test_accuracy']:.4f} ({evaluation['test_accuracy']*100:.2f}%)")
            print(f"   • Macro F1-Score: {evaluation['macro_f1']:.4f}")
            print(f"   • Weighted F1-Score: {evaluation['weighted_f1']:.4f}")
        
        # Load configuration
        config_path = os.path.join(latest_exp, 'config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            print(f"⚙️ Model Configuration:")
            print(f"   • Model Type: {config.get('model', {}).get('model_type', 'Unknown')}")
            print(f"   • Epochs: {config.get('training', {}).get('epochs', 'Unknown')}")
            print(f"   • Batch Size: {config.get('training', {}).get('batch_size', 'Unknown')}")
            print(f"   • Learning Rate: {config.get('training', {}).get('learning_rate', 'Unknown')}")
        
        # Show per-class results
        if os.path.exists(eval_path):
            classes_path = os.path.join(latest_exp, 'classes.txt')
            if os.path.exists(classes_path):
                with open(classes_path, 'r') as f:
                    classes = [line.strip() for line in f.readlines()]
                
                if 'per_class_f1' in evaluation:
                    print(f"📊 Per-Class F1-Scores:")
                    f1_scores = evaluation['per_class_f1']
                    for i, class_name in enumerate(classes):
                        if i < len(f1_scores):
                            print(f"   • {class_name}: {f1_scores[i]:.4f}")
        
        # Show file locations
        print(f"📁 Files saved to:")
        print(f"   • Results: {latest_exp}")
        print(f"   • Model: models/emotion_model_final.h5")
        
        print(f"\\n💡 To view detailed results, run: python view_results.py")
        
    except Exception as e:
        print(f"❌ Error loading results: {e}")

if __name__ == "__main__":
    show_latest_results()