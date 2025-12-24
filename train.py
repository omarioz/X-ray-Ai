"""
Training script for wrist X-ray classification model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time
import os

from config import *
from data_loader import MURAWristDataset
from transforms import get_train_transforms, get_val_transforms
from model import get_model
from utils import set_seed, save_checkpoint, load_checkpoint, calculate_metrics, print_metrics, plot_training_history


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        if (batch_idx + 1) % 50 == 0:
            print(f"  Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item():.4f}")
    
    epoch_loss = running_loss / len(dataloader)
    metrics = calculate_metrics(all_labels, all_preds)
    
    return epoch_loss, metrics['accuracy']


def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probas = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            probas = torch.softmax(outputs, dim=1)[:, 1]  # Probability of class 1 (abnormal)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probas.extend(probas.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader)
    metrics = calculate_metrics(all_labels, all_preds, all_probas)
    
    return epoch_loss, metrics


def train_model():
    """Main training function"""
    # Set random seed
    set_seed()
    
    # Device configuration
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create datasets
    print("\nLoading datasets...")
    train_dataset = MURAWristDataset(
        csv_path=TRAIN_CSV,
        data_root=DATA_ROOT,
        body_part=BODY_PART,
        transform=get_train_transforms()
    )
    
    val_dataset = MURAWristDataset(
        csv_path=VALID_CSV,
        data_root=DATA_ROOT,
        body_part=BODY_PART,
        transform=get_val_transforms()
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Calculate class weights for imbalanced dataset (if enabled)
    if USE_WEIGHTED_LOSS:
        print("\nCalculating class weights...")
        class_counts = [0, 0]  # [Normal, Abnormal]
        for label in train_dataset.labels:
            class_counts[label] += 1
        
        total_samples = sum(class_counts)
        # Balanced weights: n_samples / (n_classes * np.bincount(y))
        class_weights = [
            total_samples / (NUM_CLASSES * class_counts[0]),  # Normal
            total_samples / (NUM_CLASSES * class_counts[1])   # Abnormal
        ]
        
        print(f"Class distribution: Normal={class_counts[0]}, Abnormal={class_counts[1]}")
        print(f"Class weights: Normal={class_weights[0]:.4f}, Abnormal={class_weights[1]:.4f}")
        
        # Loss function with class weights
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        print(f"Using weighted CrossEntropyLoss")
    else:
        print("\nUsing standard CrossEntropyLoss (no class weights)")
        criterion = nn.CrossEntropyLoss()
    
    # Create model
    print(f"\nCreating model: {MODEL_NAME}...")
    model = get_model(MODEL_NAME, NUM_CLASSES, PRETRAINED)
    model = model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Resume from checkpoint if available
    start_epoch = 1
    checkpoint_path = os.path.join(CHECKPOINT_DIR, LAST_MODEL_NAME)
    if os.path.exists(checkpoint_path):
        print(f"\nResuming training from checkpoint: {checkpoint_path}")
        start_epoch, best_val_loss, best_val_acc = load_checkpoint(
            checkpoint_path, model, optimizer
        )
        start_epoch += 1  # Start from next epoch
        print(f"Resuming from epoch {start_epoch}")
    else:
        print(f"\nNo checkpoint found. Starting training from scratch.")
        best_val_acc = 0.0
        best_val_loss = float('inf')
    
    # Training history
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    patience_counter = 0
    
    print(f"\nStarting training for {NUM_EPOCHS} epochs...")
    print("=" * 60)
    
    start_time = time.time()
    
    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        epoch_start = time.time()
        
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validate
        val_loss, val_metrics = validate_epoch(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_accs.append(val_metrics['accuracy'])
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Print metrics
        print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print_metrics(val_metrics, "Validation")
        
        # Save checkpoints
        is_best = val_metrics['accuracy'] > best_val_acc
        if is_best:
            best_val_acc = val_metrics['accuracy']
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(
                model, optimizer, epoch, val_loss, val_metrics['accuracy'],
                os.path.join(CHECKPOINT_DIR, BEST_MODEL_NAME),
                is_best=True
            )
        else:
            patience_counter += 1
        
        # Save last checkpoint
        save_checkpoint(
            model, optimizer, epoch, val_loss, val_metrics['accuracy'],
            os.path.join(CHECKPOINT_DIR, LAST_MODEL_NAME),
            is_best=False
        )
        
        epoch_time = time.time() - epoch_start
        print(f"\nEpoch time: {epoch_time:.2f}s")
        
        # Early stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            print(f"Best validation accuracy: {best_val_acc:.4f}")
            break
    
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Training completed in {total_time/60:.2f} minutes")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    
    # Plot training history
    plot_training_history(
        train_losses, val_losses, train_accs, val_accs,
        save_path=os.path.join(LOG_DIR, "training_history.png")
    )
    
    print(f"\nModel saved to: {os.path.join(CHECKPOINT_DIR, BEST_MODEL_NAME)}")
    print(f"Training history saved to: {os.path.join(LOG_DIR, 'training_history.png')}")


if __name__ == "__main__":
    train_model()

