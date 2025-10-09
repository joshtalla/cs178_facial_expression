import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    precision_recall_curve, roc_curve, auc,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import label_binarize
import pandas as pd
from itertools import cycle

class ModelEvaluator:
    def __init__(self, model, class_names):
        self.model = model
        self.class_names = class_names
        self.num_classes = len(class_names)
        
    def comprehensive_evaluation(self, X_test, y_test, y_pred=None, y_pred_proba=None):
        """Perform comprehensive model evaluation"""
        
        # Get predictions if not provided
        if y_pred is None or y_pred_proba is None:
            y_pred_proba = self.model.predict(X_test)
            y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Basic metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision_macro = precision_score(y_test, y_pred, average='macro')
        recall_macro = recall_score(y_test, y_pred, average='macro')
        f1_macro = f1_score(y_test, y_pred, average='macro')
        
        precision_weighted = precision_score(y_test, y_pred, average='weighted')
        recall_weighted = recall_score(y_test, y_pred, average='weighted')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        print("=" * 60)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("=" * 60)
        print(f"Overall Accuracy: {accuracy:.4f}")
        print(f"Macro-averaged Precision: {precision_macro:.4f}")
        print(f"Macro-averaged Recall: {recall_macro:.4f}")
        print(f"Macro-averaged F1-score: {f1_macro:.4f}")
        print(f"Weighted-averaged Precision: {precision_weighted:.4f}")
        print(f"Weighted-averaged Recall: {recall_weighted:.4f}")
        print(f"Weighted-averaged F1-score: {f1_weighted:.4f}")
        
        # Detailed classification report
        print("\\n" + "=" * 60)
        print("DETAILED CLASSIFICATION REPORT")
        print("=" * 60)
        print(classification_report(y_test, y_pred, target_names=self.class_names))
        
        # Per-class analysis
        self.plot_per_class_metrics(y_test, y_pred, y_pred_proba)
        
        # Confusion matrix
        self.plot_confusion_matrix(y_test, y_pred)
        
        # ROC curves
        self.plot_roc_curves(y_test, y_pred_proba)
        
        # Precision-Recall curves
        self.plot_precision_recall_curves(y_test, y_pred_proba)
        
        # Error analysis
        self.error_analysis(X_test, y_test, y_pred, y_pred_proba)
        
        return {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
    
    def plot_per_class_metrics(self, y_test, y_pred, y_pred_proba):
        """Plot per-class performance metrics"""
        
        # Calculate per-class metrics
        precision_per_class = precision_score(y_test, y_pred, average=None)
        recall_per_class = recall_score(y_test, y_pred, average=None)
        f1_per_class = f1_score(y_test, y_pred, average=None)
        
        # Count samples per class
        unique, counts = np.unique(y_test, return_counts=True)
        samples_per_class = np.zeros(self.num_classes)
        for i, class_idx in enumerate(unique):
            samples_per_class[class_idx] = counts[i]
        
        # Create DataFrame for plotting
        metrics_df = pd.DataFrame({
            'Class': self.class_names,
            'Precision': precision_per_class,
            'Recall': recall_per_class,
            'F1-Score': f1_per_class,
            'Test Samples': samples_per_class
        })
        
        # Plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Bar plot of metrics
        x_pos = np.arange(len(self.class_names))
        width = 0.25
        
        axes[0, 0].bar(x_pos - width, precision_per_class, width, label='Precision', alpha=0.8)
        axes[0, 0].bar(x_pos, recall_per_class, width, label='Recall', alpha=0.8)
        axes[0, 0].bar(x_pos + width, f1_per_class, width, label='F1-Score', alpha=0.8)
        axes[0, 0].set_xlabel('Emotion Classes')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_title('Per-Class Performance Metrics')
        axes[0, 0].set_xticks(x_pos)
        axes[0, 0].set_xticklabels(self.class_names, rotation=45)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Sample distribution
        axes[0, 1].bar(self.class_names, samples_per_class, alpha=0.7, color='skyblue')
        axes[0, 1].set_xlabel('Emotion Classes')
        axes[0, 1].set_ylabel('Number of Test Samples')
        axes[0, 1].set_title('Test Set Class Distribution')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Performance vs sample size
        axes[1, 0].scatter(samples_per_class, f1_per_class, alpha=0.7, s=100)
        for i, class_name in enumerate(self.class_names):
            axes[1, 0].annotate(class_name, (samples_per_class[i], f1_per_class[i]), 
                              xytext=(5, 5), textcoords='offset points')
        axes[1, 0].set_xlabel('Number of Test Samples')
        axes[1, 0].set_ylabel('F1-Score')
        axes[1, 0].set_title('Performance vs Sample Size')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Confidence distribution
        max_probs = np.max(y_pred_proba, axis=1)
        axes[1, 1].hist(max_probs, bins=20, alpha=0.7, edgecolor='black')
        axes[1, 1].set_xlabel('Maximum Prediction Probability')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Prediction Confidence Distribution')
        axes[1, 1].axvline(np.mean(max_probs), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(max_probs):.3f}')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed per-class results
        print("\\n" + "=" * 60)
        print("PER-CLASS DETAILED RESULTS")
        print("=" * 60)
        for i, class_name in enumerate(self.class_names):
            print(f"{class_name}:")
            print(f"  Precision: {precision_per_class[i]:.4f}")
            print(f"  Recall: {recall_per_class[i]:.4f}")
            print(f"  F1-Score: {f1_per_class[i]:.4f}")
            print(f"  Test Samples: {int(samples_per_class[i])}")
            print()
    
    def plot_confusion_matrix(self, y_test, y_pred):
        """Plot enhanced confusion matrix"""
        cm = confusion_matrix(y_test, y_pred)
        
        # Normalize confusion matrix
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Raw confusion matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names,
                   ax=axes[0])
        axes[0].set_title('Confusion Matrix (Raw Counts)')
        axes[0].set_ylabel('True Label')
        axes[0].set_xlabel('Predicted Label')
        
        # Normalized confusion matrix
        sns.heatmap(cm_norm, annot=True, fmt='.3f', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names,
                   ax=axes[1])
        axes[1].set_title('Confusion Matrix (Normalized)')
        axes[1].set_ylabel('True Label')
        axes[1].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.show()
    
    def plot_roc_curves(self, y_test, y_pred_proba):
        """Plot ROC curves for multi-class classification"""
        
        # Binarize the output
        y_test_bin = label_binarize(y_test, classes=range(self.num_classes))
        
        # Compute ROC curve and ROC area for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(self.num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Compute micro-average ROC curve and ROC area
        fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_pred_proba.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Plot ROC curves
        plt.figure(figsize=(12, 8))
        colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red', 'green', 'purple', 'brown'])
        
        for i, color in zip(range(self.num_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'{self.class_names[i]} (AUC = {roc_auc[i]:.3f})')
        
        plt.plot(fpr["micro"], tpr["micro"], color='deeppink', linestyle=':', linewidth=4,
                label=f'Micro-average (AUC = {roc_auc["micro"]:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Multi-class ROC Curves')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_precision_recall_curves(self, y_test, y_pred_proba):
        """Plot Precision-Recall curves for multi-class classification"""
        
        # Binarize the output
        y_test_bin = label_binarize(y_test, classes=range(self.num_classes))
        
        # Compute Precision-Recall curve for each class
        precision = dict()
        recall = dict()
        pr_auc = dict()
        
        plt.figure(figsize=(12, 8))
        colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red', 'green', 'purple', 'brown'])
        
        for i, color in zip(range(self.num_classes), colors):
            precision[i], recall[i], _ = precision_recall_curve(y_test_bin[:, i], y_pred_proba[:, i])
            pr_auc[i] = auc(recall[i], precision[i])
            
            plt.plot(recall[i], precision[i], color=color, lw=2,
                    label=f'{self.class_names[i]} (AUC = {pr_auc[i]:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Multi-class Precision-Recall Curves')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def error_analysis(self, X_test, y_test, y_pred, y_pred_proba):
        """Perform detailed error analysis"""
        
        # Find misclassified samples
        misclassified = y_test != y_pred
        correct = y_test == y_pred
        
        print("\\n" + "=" * 60)
        print("ERROR ANALYSIS")
        print("=" * 60)
        print(f"Total test samples: {len(y_test)}")
        print(f"Correctly classified: {np.sum(correct)} ({np.mean(correct)*100:.2f}%)")
        print(f"Misclassified: {np.sum(misclassified)} ({np.mean(misclassified)*100:.2f}%)")
        
        if np.sum(misclassified) > 0:
            # Confidence analysis for misclassified samples
            misclassified_confidence = np.max(y_pred_proba[misclassified], axis=1)
            correct_confidence = np.max(y_pred_proba[correct], axis=1)
            
            print(f"\\nConfidence Analysis:")
            print(f"Average confidence (correct): {np.mean(correct_confidence):.4f}")
            print(f"Average confidence (misclassified): {np.mean(misclassified_confidence):.4f}")
            
            # Most common misclassifications
            misclass_pairs = list(zip(y_test[misclassified], y_pred[misclassified]))
            misclass_counts = pd.Series(misclass_pairs).value_counts()
            
            print(f"\\nMost common misclassifications:")
            for i, ((true_label, pred_label), count) in enumerate(misclass_counts.head().items()):
                print(f"  {i+1}. {self.class_names[true_label]} → {self.class_names[pred_label]}: {count} times")
        
        # Confidence distribution comparison
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        if np.sum(correct) > 0:
            plt.hist(correct_confidence, bins=20, alpha=0.7, label='Correct', color='green')
        if np.sum(misclassified) > 0:
            plt.hist(misclassified_confidence, bins=20, alpha=0.7, label='Misclassified', color='red')
        plt.xlabel('Prediction Confidence')
        plt.ylabel('Frequency')
        plt.title('Confidence Distribution: Correct vs Misclassified')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Low confidence predictions
        low_confidence_threshold = 0.6
        low_confidence_mask = np.max(y_pred_proba, axis=1) < low_confidence_threshold
        
        plt.subplot(1, 2, 2)
        low_conf_correct = np.sum(correct & low_confidence_mask)
        low_conf_wrong = np.sum(misclassified & low_confidence_mask)
        high_conf_correct = np.sum(correct & ~low_confidence_mask)
        high_conf_wrong = np.sum(misclassified & ~low_confidence_mask)
        
        categories = ['Low Confidence\\n(<0.6)', 'High Confidence\\n(≥0.6)']
        correct_counts = [low_conf_correct, high_conf_correct]
        wrong_counts = [low_conf_wrong, high_conf_wrong]
        
        x = np.arange(len(categories))
        width = 0.35
        
        plt.bar(x - width/2, correct_counts, width, label='Correct', color='green', alpha=0.7)
        plt.bar(x + width/2, wrong_counts, width, label='Misclassified', color='red', alpha=0.7)
        
        plt.xlabel('Prediction Confidence Level')
        plt.ylabel('Number of Predictions')
        plt.title('Accuracy by Confidence Level')
        plt.xticks(x, categories)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def evaluate_model_comprehensive(model, X_test, y_test, class_names):
    """Convenience function for comprehensive evaluation"""
    evaluator = ModelEvaluator(model, class_names)
    return evaluator.comprehensive_evaluation(X_test, y_test)