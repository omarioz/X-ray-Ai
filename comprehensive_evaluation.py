"""
Comprehensive evaluation script for wrist X-ray classification model
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve, classification_report

from config import *
from data_loader import MURAWristDataset
from transforms import get_val_transforms
from model import get_model
from utils import load_checkpoint, calculate_metrics, print_metrics


def comprehensive_evaluate(model_path=None, num_samples=50):
    """
    Comprehensive evaluation with detailed analysis
    
    Args:
        model_path: Path to model checkpoint
        num_samples: Number of sample images to visualize
    """
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    if model_path is None:
        model_path = os.path.join(CHECKPOINT_DIR, BEST_MODEL_NAME)
    
    print(f"\nLoading model from: {model_path}")
    model = get_model(MODEL_NAME, NUM_CLASSES, PRETRAINED)
    model = model.to(device)
    load_checkpoint(model_path, model)
    model.eval()
    
    # Create validation dataset
    print("\nLoading validation dataset...")
    val_dataset = MURAWristDataset(
        csv_path=VALID_CSV,
        data_root=DATA_ROOT,
        body_part=BODY_PART,
        transform=get_val_transforms()
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )
    
    print(f"\nEvaluating on {len(val_dataset)} validation images...")
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probas = []
    all_images = []
    all_image_paths = []
    
    # Get image paths for error analysis
    image_paths = val_dataset.images
    
    with torch.no_grad():
        img_idx = 0
        for batch_idx, (images, labels) in enumerate(val_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            probas = torch.softmax(outputs, dim=1)[:, 1]
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probas.extend(probas.cpu().numpy())
            
            # Store images and paths for visualization
            batch_paths = image_paths[img_idx:img_idx+len(images)]
            img_idx += len(images)
            
            if batch_idx < (num_samples // BATCH_SIZE + 1):
                all_images.extend([
                    (img.cpu(), label.item(), pred.item(), prob.item(), path)
                    for img, label, pred, prob, path in zip(images, labels, preds, probas, batch_paths)
                ])
    
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probas = np.array(all_probas)
    
    # Calculate metrics
    val_loss = running_loss / len(val_loader)
    metrics = calculate_metrics(all_labels, all_preds, all_probas)
    
    print("\n" + "=" * 70)
    print("COMPREHENSIVE EVALUATION RESULTS")
    print("=" * 70)
    print(f"\nTotal Images Evaluated: {len(all_labels)}")
    print(f"Validation Loss: {val_loss:.4f}")
    print_metrics(metrics, "Validation")
    
    # Detailed per-class analysis
    print("\n" + "=" * 70)
    print("PER-CLASS PERFORMANCE")
    print("=" * 70)
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, 
                                target_names=['Normal', 'Abnormal'],
                                digits=4))
    
    # Error analysis
    print("\n" + "=" * 70)
    print("ERROR ANALYSIS")
    print("=" * 70)
    errors = all_labels != all_preds
    false_positives = (all_labels == 0) & (all_preds == 1)
    false_negatives = (all_labels == 1) & (all_preds == 0)
    
    print(f"\nTotal Errors: {errors.sum()} ({100*errors.sum()/len(all_labels):.2f}%)")
    print(f"False Positives (Normal → Abnormal): {false_positives.sum()} ({100*false_positives.sum()/len(all_labels):.2f}%)")
    print(f"False Negatives (Abnormal → Normal): {false_negatives.sum()} ({100*false_negatives.sum()/len(all_labels):.2f}%)")
    
    # Confidence analysis
    print(f"\nAverage Confidence (Correct): {all_probas[~errors].mean():.4f}")
    print(f"Average Confidence (Errors): {all_probas[errors].mean():.4f}")
    
    # Create comprehensive visualizations
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS...")
    print("=" * 70)
    
    # 1. ROC Curve
    plot_roc_curve(all_labels, all_probas, save_path=os.path.join(LOG_DIR, "roc_curve.png"))
    
    # 2. Precision-Recall Curve
    plot_pr_curve(all_labels, all_probas, save_path=os.path.join(LOG_DIR, "pr_curve.png"))
    
    # 3. Confusion Matrix (visual)
    plot_confusion_matrix(all_labels, all_preds, save_path=os.path.join(LOG_DIR, "confusion_matrix.png"))
    
    # 4. Confidence Distribution
    plot_confidence_distribution(all_labels, all_probas, all_preds, 
                                save_path=os.path.join(LOG_DIR, "confidence_distribution.png"))
    
    # 5. Error Analysis - Show misclassified images
    error_images = [(img, true, pred, prob, path) 
                    for img, true, pred, prob, path in all_images 
                    if true != pred]
    if error_images:
        print(f"\nVisualizing {min(30, len(error_images))} misclassified images...")
        visualize_predictions(error_images[:30], 
                            save_path=os.path.join(LOG_DIR, "misclassified_samples.png"),
                            title="Misclassified Images")
    
    # 6. Sample predictions (correct and incorrect)
    print(f"\nVisualizing {num_samples} sample predictions...")
    visualize_predictions(all_images[:num_samples], 
                         save_path=os.path.join(LOG_DIR, "sample_predictions_comprehensive.png"))
    
    # 7. High confidence vs Low confidence predictions
    high_conf = [(img, true, pred, prob, path) 
                 for img, true, pred, prob, path in all_images 
                 if prob > 0.9 or prob < 0.1]
    low_conf = [(img, true, pred, prob, path) 
                for img, true, pred, prob, path in all_images 
                if 0.4 < prob < 0.6]
    
    if high_conf:
        print(f"\nVisualizing {min(20, len(high_conf))} high confidence predictions...")
        visualize_predictions(high_conf[:20], 
                            save_path=os.path.join(LOG_DIR, "high_confidence_samples.png"),
                            title="High Confidence Predictions")
    
    if low_conf:
        print(f"\nVisualizing {min(20, len(low_conf))} low confidence predictions...")
        visualize_predictions(low_conf[:20], 
                            save_path=os.path.join(LOG_DIR, "low_confidence_samples.png"),
                            title="Low Confidence Predictions")
    
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"\nAll visualizations saved to: {LOG_DIR}/")
    
    return metrics, all_labels, all_preds, all_probas


def plot_roc_curve(y_true, y_proba, save_path=None):
    """Plot ROC curve"""
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ ROC curve saved")
    plt.close()


def plot_pr_curve(y_true, y_proba, save_path=None):
    """Plot Precision-Recall curve"""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Precision-Recall curve saved")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """Plot confusion matrix"""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Abnormal'],
                yticklabels=['Normal', 'Abnormal'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Confusion matrix saved")
    plt.close()


def plot_confidence_distribution(y_true, y_proba, y_pred, save_path=None):
    """Plot confidence distribution for correct vs incorrect predictions"""
    correct = y_true == y_pred
    incorrect = ~correct
    
    plt.figure(figsize=(10, 6))
    plt.hist(y_proba[correct], bins=30, alpha=0.7, label='Correct Predictions', color='green')
    plt.hist(y_proba[incorrect], bins=30, alpha=0.7, label='Incorrect Predictions', color='red')
    plt.xlabel('Predicted Probability (Abnormal)')
    plt.ylabel('Frequency')
    plt.title('Confidence Distribution: Correct vs Incorrect Predictions')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Confidence distribution saved")
    plt.close()


def visualize_predictions(samples, save_path=None, num_cols=5, title="Sample Predictions"):
    """Visualize predictions with images"""
    num_samples = len(samples)
    num_rows = (num_samples + num_cols - 1) // num_cols
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 3 * num_rows))
    if num_rows == 1:
        axes = axes.reshape(1, -1)
    elif num_samples == 1:
        axes = np.array([[axes]])
    
    class_names = ['Normal', 'Abnormal']
    
    for idx, sample in enumerate(samples):
        if len(sample) == 5:
            image_tensor, true_label, pred_label, prob, path = sample
        else:
            image_tensor, true_label, pred_label, prob = sample
        
        row = idx // num_cols
        col = idx % num_cols
        ax = axes[row, col]
        
        # Denormalize image
        image = image_tensor.permute(1, 2, 0).cpu().numpy()
        image = image * np.array(NORMALIZE_STD) + np.array(NORMALIZE_MEAN)
        image = np.clip(image, 0, 1)
        
        ax.imshow(image, cmap='gray')
        
        color = 'green' if true_label == pred_label else 'red'
        title_text = f"True: {class_names[true_label]}\nPred: {class_names[pred_label]} ({prob:.2f})"
        ax.set_title(title_text, color=color, fontsize=9)
        ax.axis('off')
    
    # Hide empty subplots
    for idx in range(num_samples, num_rows * num_cols):
        row = idx // num_cols
        col = idx % num_cols
        axes[row, col].axis('off')
    
    plt.suptitle(title, fontsize=14, y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ {title} saved")
    plt.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Comprehensive evaluation of wrist X-ray model')
    parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint')
    parser.add_argument('--samples', type=int, default=50, help='Number of sample images to visualize')
    
    args = parser.parse_args()
    comprehensive_evaluate(args.model, args.samples)