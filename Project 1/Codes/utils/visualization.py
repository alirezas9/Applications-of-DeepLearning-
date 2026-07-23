# utils/visualization.py
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_history(history, save_path=None):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss over epochs')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy')
    plt.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Accuracy over epochs')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
    plt.show()

def plot_confusion_matrix(cm, class_names=None, save_path=None):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title('Confusion Matrix - Validation Set')
    plt.colorbar()
    tick_marks = np.arange(len(class_names)) if class_names else np.arange(cm.shape[0])
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
    plt.show()

def plot_misclassified_samples(X, y_true, y_pred, misclassified_indices,
                               save_path=None, num_samples=10):
    if len(misclassified_indices) == 0:
        print("Not found.")
        return
    

    show_indices = misclassified_indices[:min(num_samples, len(misclassified_indices))]
    n = len(show_indices)
    
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.flatten() if n > 1 else [axes]
    
    for i, idx in enumerate(show_indices):
        img = X[idx].reshape(28, 28)
        true_label = int(y_true[idx])
        pred_label = int(y_pred[idx])
        title = f"True: {true_label}, Pred: {pred_label}"
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f"True: {true_label}, Pred: {pred_label}", fontsize=8)
        axes[i].axis('off')
    

    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    
    plt.suptitle(f"Mis-predicted samples (total : {len(misclassified_indices)})", fontsize=12)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
    plt.show()