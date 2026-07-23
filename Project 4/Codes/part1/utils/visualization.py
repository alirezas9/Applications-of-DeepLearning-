# utils/visualization.py
import matplotlib.pyplot as plt
import os

def plot_and_save_metrics(history, num_epochs, model_type, save_dir='saved_models'):
    """
    Plots the training and validation loss/accuracy curves and saves them as a PNG image.
    
    Args:
        history (dict): Dictionary containing lists of losses and accuracies.
        num_epochs (int): Total number of training epochs.
        model_type (str): Type of architecture ('rnn', 'lstm', 'gru') used for file naming.
        save_dir (str): Relative directory path to save the generated image.
    """
    # Ensure the target directory exists using relative paths
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, num_epochs + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Loss Function Subplot (Cost Function)
    ax1.plot(epochs, history['train_loss'], label='Train Loss', color='blue', linestyle='-')
    ax1.plot(epochs, history['val_loss'], label='Val Loss', color='orange', linestyle='--')
    ax1.set_title(f'{model_type.upper()} - Loss over Epochs')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # 2. Sequence Accuracy Subplot
    ax2.plot(epochs, history['train_acc'], label='Train Acc', color='green', linestyle='-')
    ax2.plot(epochs, history['val_acc'], label='Val Acc', color='red', linestyle='--')
    ax2.set_title(f'{model_type.upper()} - Masked Accuracy over Epochs')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    # Save the plot as an image using relative paths
    save_path = os.path.join(save_dir, f'{model_type.lower()}_metrics_plot.png')
    plt.savefig(save_path, dpi=300)
    print(f"[INFO] Performance plots successfully saved as image at: {save_path}")
    
    # Display the plot in the console/notebook
    plt.show()
    plt.close()