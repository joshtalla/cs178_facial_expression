#!/usr/bin/env python3
"""
View Previous Training Results and Evaluation History
Displays comprehensive analysis of saved training experiments.
"""

import os
import sys
import json
import numpy as np
import glob
from datetime import datetime
import matplotlib.pyplot as plt

# Set encoding for Windows
if sys.platform.startswith('win'):
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# Change to project root directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

def load_experiment_data(experiment_dir):
    """Load all data from an experiment directory"""
    data = {}
    
    # Load configuration
    config_path = os.path.join(experiment_dir, 'config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            data['config'] = json.load(f)
    
    # Load training history
    history_path = os.path.join(experiment_dir, 'training_history.npz')
    if os.path.exists(history_path):
        history_data = np.load(history_path)
        data['history'] = {key: history_data[key] for key in history_data.files}
    
    # Load evaluation results
    eval_path = os.path.join(experiment_dir, 'evaluation_results.npz')
    if os.path.exists(eval_path):
        eval_data = np.load(eval_path)
        data['evaluation'] = {key: eval_data[key] for key in eval_data.files}
    
    # Load classes
    classes_path = os.path.join(experiment_dir, 'classes.txt')
    if os.path.exists(classes_path):
        with open(classes_path, 'r') as f:
            data['classes'] = [line.strip() for line in f.readlines()]
    
    return data

def format_experiment_date(experiment_name):
    """Extract and format date from experiment name"""
    try:
        # Extract timestamp from experiment_YYYYMMDD_HHMMSS
        timestamp = experiment_name.split('_')[1] + '_' + experiment_name.split('_')[2]
        dt = datetime.strptime(timestamp, '%Y%m%d_%H%M%S')
        return dt.strftime('%Y-%m-%d %H:%M:%S')
    except:
        return experiment_name

def display_experiment_summary(experiment_dir, data):
    """Display a comprehensive summary of an experiment"""
    experiment_name = os.path.basename(experiment_dir)
    formatted_date = format_experiment_date(experiment_name)
    
    print("=" * 80)
    print(f"📊 EXPERIMENT: {experiment_name}")
    print(f"📅 DATE: {formatted_date}")
    print("=" * 80)
    
    # Configuration Summary
    if 'config' in data:
        config = data['config']
        print("🔧 CONFIGURATION:")
        print(f"   Model Type: {config.get('model', {}).get('model_type', 'Unknown')}")
        print(f"   Epochs: {config.get('training', {}).get('epochs', 'Unknown')}")
        print(f"   Batch Size: {config.get('training', {}).get('batch_size', 'Unknown')}")
        print(f"   Learning Rate: {config.get('training', {}).get('learning_rate', 'Unknown')}")
        print(f"   Image Size: {config.get('data', {}).get('target_size', 'Unknown')}")
        print(f"   Optimizer: {config.get('training', {}).get('optimizer', 'Unknown')}")
        print()
    
    # Training History Summary
    if 'history' in data:
        history = data['history']
        print("📈 TRAINING PROGRESS:")
        
        # Get final metrics
        final_epoch = len(history.get('accuracy', []))
        if final_epoch > 0:
            final_train_acc = history['accuracy'][-1] if 'accuracy' in history else 0
            final_val_acc = history['val_accuracy'][-1] if 'val_accuracy' in history else 0
            final_train_loss = history['loss'][-1] if 'loss' in history else 0
            final_val_loss = history['val_loss'][-1] if 'val_loss' in history else 0
            
            print(f"   Total Epochs: {final_epoch}")
            print(f"   Final Training Accuracy: {final_train_acc:.4f}")
            print(f"   Final Validation Accuracy: {final_val_acc:.4f}")
            print(f"   Final Training Loss: {final_train_loss:.4f}")
            print(f"   Final Validation Loss: {final_val_loss:.4f}")
            
            # Best validation accuracy
            if 'val_accuracy' in history:
                best_val_acc = max(history['val_accuracy'])
                best_epoch = history['val_accuracy'].index(best_val_acc) + 1
                print(f"   Best Validation Accuracy: {best_val_acc:.4f} (Epoch {best_epoch})")
        print()
    
    # Evaluation Results Summary
    if 'evaluation' in data:
        evaluation = data['evaluation']
        print("🎯 FINAL EVALUATION:")
        
        if 'test_accuracy' in evaluation:
            print(f"   Test Accuracy: {evaluation['test_accuracy']:.4f}")
        if 'macro_precision' in evaluation:
            print(f"   Macro Precision: {evaluation['macro_precision']:.4f}")
        if 'macro_recall' in evaluation:
            print(f"   Macro Recall: {evaluation['macro_recall']:.4f}")
        if 'macro_f1' in evaluation:
            print(f"   Macro F1-Score: {evaluation['macro_f1']:.4f}")
        if 'weighted_precision' in evaluation:
            print(f"   Weighted Precision: {evaluation['weighted_precision']:.4f}")
        if 'weighted_recall' in evaluation:
            print(f"   Weighted Recall: {evaluation['weighted_recall']:.4f}")
        if 'weighted_f1' in evaluation:
            print(f"   Weighted F1-Score: {evaluation['weighted_f1']:.4f}")
        print()
    
    # Per-class results
    if 'evaluation' in data and 'classes' in data:
        if 'per_class_precision' in data['evaluation']:
            print("📋 PER-CLASS RESULTS:")
            classes = data['classes']
            precisions = data['evaluation']['per_class_precision']
            recalls = data['evaluation']['per_class_recall']
            f1_scores = data['evaluation']['per_class_f1']
            supports = data['evaluation']['per_class_support']
            
            print(f"{'Class':<12} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<8}")
            print("-" * 60)
            for i, class_name in enumerate(classes):
                if i < len(precisions):
                    print(f"{class_name:<12} {precisions[i]:<10.4f} {recalls[i]:<10.4f} {f1_scores[i]:<10.4f} {int(supports[i]):<8}")
            print()

def plot_training_history(data, experiment_name, save_path=None):
    """Plot training history"""
    if 'history' not in data:
        print("❌ No training history data found")
        return
    
    history = data['history']
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Training History - {experiment_name}', fontsize=16)
    
    epochs = range(1, len(history.get('accuracy', [])) + 1)
    
    # Plot accuracy
    if 'accuracy' in history and 'val_accuracy' in history:
        axes[0, 0].plot(epochs, history['accuracy'], 'b-', label='Training Accuracy')
        axes[0, 0].plot(epochs, history['val_accuracy'], 'r-', label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
    
    # Plot loss
    if 'loss' in history and 'val_loss' in history:
        axes[0, 1].plot(epochs, history['loss'], 'b-', label='Training Loss')
        axes[0, 1].plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
    
    # Plot top-2 accuracy if available
    if 'top_2_accuracy' in history and 'val_top_2_accuracy' in history:
        axes[1, 0].plot(epochs, history['top_2_accuracy'], 'g-', label='Training Top-2 Accuracy')
        axes[1, 0].plot(epochs, history['val_top_2_accuracy'], 'orange', label='Validation Top-2 Accuracy')
        axes[1, 0].set_title('Top-2 Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Top-2 Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    # Plot learning rate if available
    if 'learning_rate' in history:
        axes[1, 1].plot(epochs, history['learning_rate'], 'm-', label='Learning Rate')
        axes[1, 1].set_title('Learning Rate')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        axes[1, 1].set_yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Training history plot saved to: {save_path}")
    
    plt.show()

def list_all_experiments():
    """List all available experiments"""
    outputs_dir = "outputs"
    
    if not os.path.exists(outputs_dir):
        print("❌ No outputs directory found")
        return []
    
    experiments = glob.glob(os.path.join(outputs_dir, "experiment_*"))
    experiments.sort(reverse=True)  # Most recent first
    
    if not experiments:
        print("❌ No experiment results found")
        return []
    
    print("📁 AVAILABLE EXPERIMENTS:")
    print("=" * 60)
    
    for i, exp_dir in enumerate(experiments, 1):
        exp_name = os.path.basename(exp_dir)
        formatted_date = format_experiment_date(exp_name)
        
        # Quick check for available data
        has_config = os.path.exists(os.path.join(exp_dir, 'config.json'))
        has_history = os.path.exists(os.path.join(exp_dir, 'training_history.npz'))
        has_eval = os.path.exists(os.path.join(exp_dir, 'evaluation_results.npz'))
        
        status_icons = ""
        if has_config: status_icons += "⚙️"
        if has_history: status_icons += "📈"
        if has_eval: status_icons += "🎯"
        
        print(f"{i:2d}. {exp_name}")
        print(f"    📅 {formatted_date}")
        print(f"    📊 Data: {status_icons}")
        print()
    
    return experiments

def view_specific_experiment(experiment_path):
    """View details of a specific experiment"""
    if not os.path.exists(experiment_path):
        print(f"❌ Experiment not found: {experiment_path}")
        return
    
    print(f"📖 Loading experiment data from: {os.path.basename(experiment_path)}")
    data = load_experiment_data(experiment_path)
    
    if not data:
        print("❌ No data found in experiment directory")
        return
    
    display_experiment_summary(experiment_path, data)
    
    # Ask if user wants to see plots
    if 'history' in data:
        try:
            response = input("📊 Would you like to see training plots? (y/n): ").lower().strip()
            if response in ['y', 'yes']:
                plot_training_history(data, os.path.basename(experiment_path))
        except:
            print("📊 Skipping interactive plot...")

def compare_experiments():
    """Compare multiple experiments"""
    experiments = list_all_experiments()
    
    if len(experiments) < 2:
        print("❌ Need at least 2 experiments to compare")
        return
    
    print("📊 EXPERIMENT COMPARISON:")
    print("=" * 100)
    print(f"{'Experiment':<25} {'Date':<17} {'Final Val Acc':<12} {'Test Acc':<10} {'Epochs':<7}")
    print("-" * 100)
    
    for exp_dir in experiments:
        exp_name = os.path.basename(exp_dir)
        formatted_date = format_experiment_date(exp_name)
        
        data = load_experiment_data(exp_dir)
        
        # Get metrics
        val_acc = "N/A"
        test_acc = "N/A"
        epochs = "N/A"
        
        if 'history' in data and 'val_accuracy' in data['history']:
            val_acc = f"{data['history']['val_accuracy'][-1]:.4f}"
        
        if 'evaluation' in data and 'test_accuracy' in data['evaluation']:
            test_acc = f"{data['evaluation']['test_accuracy']:.4f}"
        
        if 'config' in data:
            epochs = str(data['config'].get('training', {}).get('epochs', 'N/A'))
        
        print(f"{exp_name:<25} {formatted_date:<17} {val_acc:<12} {test_acc:<10} {epochs:<7}")

def main():
    """Main function with menu interface"""
    print("🔍 Training Results and History Viewer")
    print("=" * 50)
    
    while True:
        print("\n📋 Options:")
        print("1. List all experiments")
        print("2. View latest experiment details")
        print("3. View specific experiment")
        print("4. Compare all experiments")
        print("5. Plot training history")
        print("6. Exit")
        
        try:
            choice = input("\n🔢 Select option (1-6): ").strip()
            
            if choice == '1':
                list_all_experiments()
            
            elif choice == '2':
                experiments = glob.glob("outputs/experiment_*")
                if experiments:
                    latest = max(experiments, key=os.path.getctime)
                    view_specific_experiment(latest)
                else:
                    print("❌ No experiments found")
            
            elif choice == '3':
                experiments = list_all_experiments()
                if experiments:
                    try:
                        idx = int(input("Enter experiment number: ")) - 1
                        if 0 <= idx < len(experiments):
                            view_specific_experiment(experiments[idx])
                        else:
                            print("❌ Invalid experiment number")
                    except ValueError:
                        print("❌ Please enter a valid number")
            
            elif choice == '4':
                compare_experiments()
            
            elif choice == '5':
                experiments = list_all_experiments()
                if experiments:
                    try:
                        idx = int(input("Enter experiment number for plot: ")) - 1
                        if 0 <= idx < len(experiments):
                            data = load_experiment_data(experiments[idx])
                            exp_name = os.path.basename(experiments[idx])
                            plot_training_history(data, exp_name)
                        else:
                            print("❌ Invalid experiment number")
                    except ValueError:
                        print("❌ Please enter a valid number")
            
            elif choice == '6':
                print("👋 Goodbye!")
                break
            
            else:
                print("❌ Invalid option. Please select 1-6.")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()