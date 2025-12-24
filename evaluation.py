"""
Evaluation script for wrist X-ray classification model
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os

from config import *
from data_loader import MURAWristDataset
from transforms import get_val_transforms
from model import get_model
from utils import load_checkpoint, calculate_metrics, print_metrics


def evaluate_model(model_path=None, num_samples=10):
    """
    Evaluate the trained model on validation set
    
    Args:
        model_path: Path to model checkpoint (default: best model)
        num_samples: Number of sample images to visualize
    """
    # Device configuration
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    if model_path is None:
        model_path = os.path.join(CHECKPOINT_DIR, BEST_MODEL_NAME)
    
    print(f"\nLoading model from: {model_path}")
    model = get_model(MODEL_NAME, NUM_CLASSES, PRETRAINED)
    model = model.to(device)
    
    # Load checkpoint
    epoch, loss, acc = load_checkpoint(model_path, model)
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
    
    # Evaluate on full validation set
    print("\nEvaluating on validation set...")
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probas = []
    all_images = []
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(val_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            probas = torch.softmax(outputs, dim=1)[:, 1]  # Probability of abnormal
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probas.extend(probas.cpu().numpy())
            
            # Store some images for visualization
            if batch_idx < num_samples // BATCH_SIZE + 1:
                all_images.extend([
                    (img.cpu(), label.item(), pred.item(), prob.item())
                    for img, label, pred, prob in zip(images, labels, preds, probas)
                ])
    
    # Calculate metrics
    val_loss = running_loss / len(val_loader)
    metrics = calculate_metrics(all_labels, all_preds, all_probas)
    
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Validation Loss: {val_loss:.4f}")
    print_metrics(metrics, "Validation")
    
    # Visualize sample predictions
    print(f"\nVisualizing {min(num_samples, len(all_images))} sample predictions...")
    visualize_predictions(all_images[:num_samples], save_path=os.path.join(LOG_DIR, "sample_predictions.png"))
    
    return metrics, all_labels, all_preds, all_probas


def visualize_predictions(samples, save_path=None, num_cols=5):
    """
    Visualize sample predictions with images
    
    Args:
        samples: List of (image_tensor, true_label, pred_label, probability)
        save_path: Path to save the visualization
        num_cols: Number of columns in the grid
    """
    num_samples = len(samples)
    num_rows = (num_samples + num_cols - 1) // num_cols
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 3 * num_rows))
    if num_rows == 1:
        axes = axes.reshape(1, -1)
    
    class_names = ['Normal', 'Abnormal']
    
    for idx, (image_tensor, true_label, pred_label, prob) in enumerate(samples):
        row = idx // num_cols
        col = idx % num_cols
        ax = axes[row, col]
        
        # Denormalize image for display
        image = image_tensor.permute(1, 2, 0).cpu().numpy()
        image = image * np.array(NORMALIZE_STD) + np.array(NORMALIZE_MEAN)
        image = np.clip(image, 0, 1)
        
        ax.imshow(image, cmap='gray')
        
        # Color: green for correct, red for incorrect
        color = 'green' if true_label == pred_label else 'red'
        title = f"True: {class_names[true_label]}\nPred: {class_names[pred_label]} ({prob:.2f})"
        ax.set_title(title, color=color, fontsize=10)
        ax.axis('off')
    
    # Hide empty subplots
    for idx in range(num_samples, num_rows * num_cols):
        row = idx // num_cols
        col = idx % num_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Sample predictions saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def predict_single_image(image_path, model_path=None):
    """
    Predict on a single image
    
    Args:
        image_path: Path to the image file
        model_path: Path to model checkpoint (default: best model)
    
    Returns:
        prediction: 'Normal' or 'Abnormal'
        confidence: Probability score
    """
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    
    # Load model
    if model_path is None:
        model_path = os.path.join(CHECKPOINT_DIR, BEST_MODEL_NAME)
    
    model = get_model(MODEL_NAME, NUM_CLASSES, PRETRAINED)
    model = model.to(device)
    load_checkpoint(model_path, model)
    model.eval()
    
    # Load and preprocess image
    transform = get_val_transforms()
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(image_tensor)
        proba = torch.softmax(output, dim=1)
        pred_class = torch.argmax(proba, dim=1).item()
        confidence = proba[0][pred_class].item()
    
    class_name = ['Normal', 'Abnormal'][pred_class]
    
    print(f"\nImage: {image_path}")
    print(f"Prediction: {class_name}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Probabilities: Normal={proba[0][0]:.4f}, Abnormal={proba[0][1]:.4f}")
    
    return class_name, confidence


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate wrist X-ray classification model')
    parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint')
    parser.add_argument('--samples', type=int, default=10, help='Number of sample images to visualize')
    parser.add_argument('--image', type=str, default=None, help='Path to single image for prediction')
    
    args = parser.parse_args()
    
    if args.image:
        # Predict on single image
        predict_single_image(args.image, args.model)
    else:
        # Full evaluation
        evaluate_model(args.model, args.samples)