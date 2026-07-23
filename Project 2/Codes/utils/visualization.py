import os
import matplotlib.pyplot as plt
import numpy as np
import torch

import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_training_results(train_losses, val_losses, train_accs, val_accs, save_path=None):
    """Plots and saves the Loss and Accuracy curves."""
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label='Train Loss')
    plt.plot(epochs, val_losses, 'r-', label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'b-', label='Train Acc')
    plt.plot(epochs, val_accs, 'r-', label='Val Acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    if save_path:
        # Get the directory path (e.g., "outputs" from "outputs/block_a_curves.png")
        dir_name = os.path.dirname(save_path)
        
        # If the directory path is not empty and doesn't exist, create it
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
            print(f"Created directory: {dir_name}")
            
        plt.savefig(save_path)
    plt.show()

def visualize_predictions(model, loader, device, num_images=5):
    """Displays a few images from the test set with predicted vs actual labels."""
    model.eval()
    images, labels = next(iter(loader))
    images, labels = images[:num_images].to(device), labels[:num_images]
    
    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
    
    plt.figure(figsize=(15, 3))
    for i in range(num_images):
        img = images[i].cpu().squeeze().numpy()
        plt.subplot(1, num_images, i+1)
        plt.imshow(img, cmap='gray')
        plt.title(f"Pred: {preds[i].item()} | True: {labels[i].item()}")
        plt.axis('off')
    plt.show()

def plot_confusion_matrix(model, loader, device, classes=None, save_path=None):
    """
    Evaluates the model on the provided loader, calculates the confusion matrix,
    and plots it as a heatmap.
    """
    model.eval()
    all_preds = []
    all_targets = []
    
    # 1. Gather all predictions and true labels from the dataset
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())
            
    # 2. Compute the confusion matrix
    cm = confusion_matrix(all_targets, all_preds)
    
    # 3. Plotting
    plt.figure(figsize=(10, 8))
    
    if classes is None:
        classes = [str(i) for i in range(10)] # Default 0-9 digits for Persian MNIST
        
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=classes, 
        yticklabels=classes
    )
    
    plt.title('Confusion Matrix (Best Model Evaluated on Test Set)')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    # --- AUTO-CREATE DIRECTORY IF MISSING ---
    if save_path:
        dir_name = os.path.dirname(save_path)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
            print(f"Created directory: {dir_name}")
        plt.savefig(save_path)
        print(f"Confusion matrix saved to: {save_path}")
        
    plt.show()