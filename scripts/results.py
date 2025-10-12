#!/usr/bin/env python3
"""
Unified Results Viewer for Emotion Recognition
Combines all results viewing, analysis, and comparison functionality.
"""

import os
import sys
import json
import numpy as np
import glob
import argparse
from datetime import datetime

# Set encoding for Windows
if sys.platform.startswith('win'):
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# Change to project root directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

class ResultsViewer:
    """Unified results viewing and analysis class"""
    
    def __init__(self):
        self.outputs_dir = "outputs"
        self.models_dir = "models"
    
    def find_experiments(self):
        """Find all available experiments"""
        if not os.path.exists(self.outputs_dir):
            return []
        
        experiments = glob.glob(os.path.join(self.outputs_dir, "experiment_*"))
        experiments.sort(reverse=True)  # Most recent first
        return experiments
    
    def get_latest_experiment(self):
        """Get the most recent experiment"""
        experiments = self.find_experiments()
        return experiments[0] if experiments else None
    
    def format_experiment_date(self, experiment_name):
        """Extract and format date from experiment name"""
        try:
            # Extract timestamp from experiment_YYYYMMDD_HHMMSS
            parts = experiment_name.split('_')
            if len(parts) >= 3:
                timestamp = f"{parts[1]}_{parts[2]}"
                dt = datetime.strptime(timestamp, '%Y%m%d_%H%M%S')
                return dt.strftime('%Y-%m-%d %H:%M:%S')
        except:
            pass
        return experiment_name
    
    def load_experiment_data(self, experiment_dir):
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
    
    def show_quick_summary(self):
        """Show a quick summary of the latest results"""
        latest_exp = self.get_latest_experiment()
        if not latest_exp:
            print("No experiment results found")
            return
        
        exp_name = os.path.basename(latest_exp)
        formatted_date = self.format_experiment_date(exp_name)
        
        print("Latest Training Results")
        print("=" * 50)
        print(f"Experiment: {exp_name}")
        print(f"Date: {formatted_date}")
        print()
        
        data = self.load_experiment_data(latest_exp)
        
        # Training progress
        if 'history' in data:
            history = data['history']
            final_epoch = len(history.get('accuracy', []))
            if final_epoch > 0:
                final_train_acc = history['accuracy'][-1]
                final_val_acc = history['val_accuracy'][-1]
                best_val_acc = max(history['val_accuracy'])
                best_epoch = list(history['val_accuracy']).index(best_val_acc) + 1
                
                print("Training Progress:")
                print(f"   • Total Epochs: {final_epoch}")
                print(f"   • Final Training Accuracy: {final_train_acc:.2%}")
                print(f"   • Final Validation Accuracy: {final_val_acc:.2%}")
                print(f"   • Best Validation Accuracy: {best_val_acc:.2%} (epoch {best_epoch})")
                print()
        
        # Test results
        if 'evaluation' in data:
            evaluation = data['evaluation']
            print("Final Test Results:")
            if 'test_accuracy' in evaluation:
                print(f"   • Test Accuracy: {evaluation['test_accuracy']:.2%}")
            if 'macro_f1' in evaluation:
                print(f"   • Macro F1-Score: {evaluation['macro_f1']:.4f}")
            if 'weighted_f1' in evaluation:
                print(f"   • Weighted F1-Score: {evaluation['weighted_f1']:.4f}")
            print()
        
        # Configuration
        if 'config' in data:
            config = data['config']
            print("Configuration:")
            print(f"   • Model Type: {config.get('model', {}).get('model_type', 'Unknown')}")
            print(f"   • Epochs: {config.get('training', {}).get('epochs', 'Unknown')}")
            print(f"   • Batch Size: {config.get('training', {}).get('batch_size', 'Unknown')}")
            print(f"   • Learning Rate: {config.get('training', {}).get('learning_rate', 'Unknown')}")
            print()
        
        print("Files:")
        print(f"   • Results: {latest_exp}")
        print(f"   • Model: models/emotion_model_final.h5")
        print()
        print("Next Steps:")
        print("   • Detailed analysis: python scripts/results.py --detailed")
        print("   • Compare experiments: python scripts/results.py --compare")
        print("   • Use model: python run.py --desktop-app")
    
    def show_detailed_analysis(self, experiment_path=None):
        """Show detailed analysis of an experiment"""
        if experiment_path is None:
            experiment_path = self.get_latest_experiment()
        
        if not experiment_path:
            print("No experiment results found")
            return
        
        if not os.path.exists(experiment_path):
            print(f"Experiment not found: {experiment_path}")
            return
        
        exp_name = os.path.basename(experiment_path)
        formatted_date = self.format_experiment_date(exp_name)
        
        print("Detailed Experiment Analysis")
        print("=" * 80)
        print(f"Experiment: {exp_name}")
        print(f"Date: {formatted_date}")
        print("=" * 80)
        
        data = self.load_experiment_data(experiment_path)
        
        # Configuration details
        if 'config' in data:
            config = data['config']
            print("Configuration:")
            print(f"   Model Type: {config.get('model', {}).get('model_type', 'Unknown')}")
            print(f"   Epochs: {config.get('training', {}).get('epochs', 'Unknown')}")
            print(f"   Batch Size: {config.get('training', {}).get('batch_size', 'Unknown')}")
            print(f"   Learning Rate: {config.get('training', {}).get('learning_rate', 'Unknown')}")
            print(f"   Image Size: {config.get('data', {}).get('target_size', 'Unknown')}")
            print(f"   Optimizer: {config.get('training', {}).get('optimizer', 'Unknown')}")
            print(f"   Class Weights: {config.get('training', {}).get('use_class_weights', 'Unknown')}")
            print()
        
        # Training progress details
        if 'history' in data:
            history = data['history']
            final_epoch = len(history.get('accuracy', []))
            
            if final_epoch > 0:
                print("Training Progress:")
                final_train_acc = history['accuracy'][-1]
                final_val_acc = history['val_accuracy'][-1]
                final_train_loss = history['loss'][-1]
                final_val_loss = history['val_loss'][-1]
                
                print(f"   Total Epochs: {final_epoch}")
                print(f"   Final Training Accuracy: {final_train_acc:.4f}")
                print(f"   Final Validation Accuracy: {final_val_acc:.4f}")
                print(f"   Final Training Loss: {final_train_loss:.4f}")
                print(f"   Final Validation Loss: {final_val_loss:.4f}")
                
                # Best metrics
                best_val_acc = max(history['val_accuracy'])
                best_epoch = list(history['val_accuracy']).index(best_val_acc) + 1
                print(f"   Best Validation Accuracy: {best_val_acc:.4f} (Epoch {best_epoch})")
                print()
        
        # Comprehensive evaluation
        if 'evaluation' in data:
            evaluation = data['evaluation']
            print("Final Evaluation Metrics:")
            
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
            classes = data['classes']
            evaluation = data['evaluation']
            
            if 'per_class_precision' in evaluation:
                print("Per-Class Results:")
                print(f"{'Class':<12} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<8}")
                print("-" * 60)
                
                precisions = evaluation['per_class_precision']
                recalls = evaluation['per_class_recall']
                f1_scores = evaluation['per_class_f1']
                supports = evaluation['per_class_support']
                
                for i, class_name in enumerate(classes):
                    if i < len(precisions):
                        print(f"{class_name:<12} {precisions[i]:<10.4f} {recalls[i]:<10.4f} {f1_scores[i]:<10.4f} {int(supports[i]):<8}")
                print()
        
        # Show plots option
        try:
            response = input("Would you like to see training plots? (y/n): ").lower().strip()
            if response in ['y', 'yes']:
                self.plot_training_history(data, exp_name)
        except:
            pass
    
    def plot_training_history(self, data, experiment_name):
        """Plot training history"""
        if 'history' not in data:
            print("No training history data found")
            return
        
        try:
            import matplotlib.pyplot as plt
            
            history = data['history']
            epochs = range(1, len(history.get('accuracy', [])) + 1)
            
            # Create figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Training History - {experiment_name}', fontsize=16)
            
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
            
            # Additional plots if available
            if 'top_2_accuracy' in history:
                axes[1, 0].plot(epochs, history['top_2_accuracy'], 'g-', label='Training Top-2')
                axes[1, 0].plot(epochs, history['val_top_2_accuracy'], 'orange', label='Validation Top-2')
                axes[1, 0].set_title('Top-2 Accuracy')
                axes[1, 0].set_xlabel('Epoch')
                axes[1, 0].set_ylabel('Top-2 Accuracy')
                axes[1, 0].legend()
                axes[1, 0].grid(True)
            
            if 'learning_rate' in history:
                axes[1, 1].plot(epochs, history['learning_rate'], 'm-', label='Learning Rate')
                axes[1, 1].set_title('Learning Rate')
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Learning Rate')
                axes[1, 1].legend()
                axes[1, 1].grid(True)
                axes[1, 1].set_yscale('log')
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("Matplotlib not available. Install with: pip install matplotlib")
        except Exception as e:
            print(f"Error creating plots: {e}")
    
    def list_all_experiments(self):
        """List all available experiments"""
        experiments = self.find_experiments()
        
        if not experiments:
            print("No experiment results found")
            return []
        
        print("Available Experiments")
        print("=" * 80)
        
        for i, exp_dir in enumerate(experiments, 1):
            exp_name = os.path.basename(exp_dir)
            formatted_date = self.format_experiment_date(exp_name)
            
            # Quick check for available data
            has_config = os.path.exists(os.path.join(exp_dir, 'config.json'))
            has_history = os.path.exists(os.path.join(exp_dir, 'training_history.npz'))
            has_eval = os.path.exists(os.path.join(exp_dir, 'evaluation_results.npz'))
            
            status = []
            if has_config: status.append("Config")
            if has_history: status.append("History")
            if has_eval: status.append("Evaluation")
            
            print(f"{i:2d}. {exp_name}")
            print(f"    Date: {formatted_date}")
            print(f"    Data: {', '.join(status) if status else 'No data'}")
            print()
        
        return experiments
    
    def compare_experiments(self):
        """Compare multiple experiments"""
        experiments = self.find_experiments()
        
        if len(experiments) < 2:
            print("Need at least 2 experiments to compare")
            return
        
        print("Experiment Comparison")
        print("=" * 120)
        print(f"{'Experiment':<25} {'Date':<17} {'Final Val Acc':<14} {'Test Acc':<10} {'Epochs':<8} {'Best Epoch':<10}")
        print("-" * 120)
        
        for exp_dir in experiments:
            exp_name = os.path.basename(exp_dir)
            formatted_date = self.format_experiment_date(exp_name)
            
            data = self.load_experiment_data(exp_dir)
            
            # Get metrics
            val_acc = "N/A"
            test_acc = "N/A"
            epochs = "N/A"
            best_epoch = "N/A"
            
            if 'history' in data and 'val_accuracy' in data['history']:
                val_acc = f"{data['history']['val_accuracy'][-1]:.4f}"
                best_val_acc = max(data['history']['val_accuracy'])
                best_epoch = str(list(data['history']['val_accuracy']).index(best_val_acc) + 1)
            
            if 'evaluation' in data and 'test_accuracy' in data['evaluation']:
                test_acc = f"{data['evaluation']['test_accuracy']:.4f}"
            
            if 'config' in data:
                epochs = str(data['config'].get('training', {}).get('epochs', 'N/A'))
            
            print(f"{exp_name:<25} {formatted_date:<17} {val_acc:<14} {test_acc:<10} {epochs:<8} {best_epoch:<10}")
    
    def run_interactive_menu(self):
        """Interactive menu for results viewing"""
        while True:
            print("\nResults Viewer")
            print("=" * 40)
            print("1. Quick Summary (latest results)")
            print("2. Detailed Analysis (latest)")
            print("3. List All Experiments")
            print("4. View Specific Experiment")
            print("5. Compare All Experiments")
            print("6. Plot Training History")
            print("7. Exit")
            print("=" * 40)
            
            try:
                choice = input("Select option (1-7): ").strip()
                
                if choice == '1':
                    self.show_quick_summary()
                
                elif choice == '2':
                    self.show_detailed_analysis()
                
                elif choice == '3':
                    self.list_all_experiments()
                
                elif choice == '4':
                    experiments = self.list_all_experiments()
                    if experiments:
                        try:
                            idx = int(input("Enter experiment number: ")) - 1
                            if 0 <= idx < len(experiments):
                                self.show_detailed_analysis(experiments[idx])
                            else:
                                print("Invalid experiment number")
                        except ValueError:
                            print("Please enter a valid number")
                
                elif choice == '5':
                    self.compare_experiments()
                
                elif choice == '6':
                    experiments = self.list_all_experiments()
                    if experiments:
                        try:
                            idx = int(input("Enter experiment number for plot: ")) - 1
                            if 0 <= idx < len(experiments):
                                data = self.load_experiment_data(experiments[idx])
                                exp_name = os.path.basename(experiments[idx])
                                self.plot_training_history(data, exp_name)
                            else:
                                print("Invalid experiment number")
                        except ValueError:
                            print("Please enter a valid number")
                
                elif choice == '7':
                    print("Goodbye!")
                    break
                
                else:
                    print("Invalid option. Please select 1-7.")
                    
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")

def main():
    """Main function with command line argument support"""
    parser = argparse.ArgumentParser(description='Emotion Recognition Results Viewer')
    parser.add_argument('--quick', action='store_true', help='Show quick summary of latest results')
    parser.add_argument('--detailed', action='store_true', help='Show detailed analysis of latest results')
    parser.add_argument('--list', action='store_true', help='List all experiments')
    parser.add_argument('--compare', action='store_true', help='Compare all experiments')
    parser.add_argument('--plot', action='store_true', help='Plot training history of latest experiment')
    parser.add_argument('--interactive', action='store_true', help='Run interactive menu')
    parser.add_argument('--experiment', type=str, help='View specific experiment by name')
    
    args = parser.parse_args()
    
    viewer = ResultsViewer()
    
    # If no arguments provided, show quick summary
    if not any(vars(args).values()):
        viewer.show_quick_summary()
        return
    
    if args.quick:
        viewer.show_quick_summary()
    elif args.detailed:
        viewer.show_detailed_analysis()
    elif args.list:
        viewer.list_all_experiments()
    elif args.compare:
        viewer.compare_experiments()
    elif args.plot:
        latest = viewer.get_latest_experiment()
        if latest:
            data = viewer.load_experiment_data(latest)
            viewer.plot_training_history(data, os.path.basename(latest))
        else:
            print("No experiments found")
    elif args.experiment:
        experiment_path = os.path.join("outputs", args.experiment)
        viewer.show_detailed_analysis(experiment_path)
    elif args.interactive:
        viewer.run_interactive_menu()
    else:
        print("No valid option selected. Use --help for usage information.")

if __name__ == "__main__":
    main()