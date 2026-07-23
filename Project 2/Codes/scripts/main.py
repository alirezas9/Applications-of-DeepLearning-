import os
import sys 
import yaml
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataloader import PersianMNISTDataModule
from models.model import BaseNetwork, ResidualBlock, BlockB, BlockC
from scripts.train import train_one_epoch, validate
from utils.visualization import plot_training_results, visualize_predictions, plot_confusion_matrix

# Configuration
CONFIG_PATH = "config/config.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

# Extract config details
BATCH_SIZE = config['data']['batch_size']
FILE_PATH = config['data']['file_path']

EPOCHS = config['training']['epochs']
SAVE_DIR = config['training']['save_dir']
NUM_CLASSES = config['model'].get('num_classes', 10) if 'model' in config else 10

os.makedirs(SAVE_DIR, exist_ok=True)

# 1. Load Data
dm = PersianMNISTDataModule(file_path='data\dataset\mnist.pkl.gz', batch_size=BATCH_SIZE)
dm.setup()
train_loader, val_loader, test_loader = dm.get_loaders()

# 2. Initialize Network (Starting with Block A for Question 2)
configured_device = config['training']['device']
device = torch.device('cuda' if configured_device == 'cuda' and torch.cuda.is_available() else 'cpu')

model = BaseNetwork(block_class=BlockC).to(device)
criterion = nn.CrossEntropyLoss()
# Optimizer
opt_config = config['optimizer']
opt_type = opt_config['type'].lower()
lr = opt_config['learning_rate']

if opt_type == "sgd":
    # Get SGD-specific parameters
    momentum = opt_config['sgd']['momentum']
    weight_decay = opt_config['sgd']['weight_decay']
    
    optimizer = optim.SGD(
        model.parameters(), 
        lr=lr, 
        momentum=momentum, 
        weight_decay=weight_decay
    )
    print(f"Initialized SGD Optimizer (lr={lr}, momentum={momentum}, weight_decay={weight_decay})")
    
elif opt_type == "adam":
    # Get Adam-specific parameters
    weight_decay = opt_config['adam']['weight_decay']
    
    optimizer = optim.Adam(
        model.parameters(), 
        lr=lr, 
        weight_decay=weight_decay
    )
    print(f"Initialized Adam Optimizer (lr={lr}, weight_decay={weight_decay})")
    
else:
    raise ValueError(f"Unsupported optimizer type defined in config: '{opt_type}'")

# Tracking metrics for the report
history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
best_val_acc = 0.0

# 3. Training Loop
for epoch in range(1, EPOCHS + 1):
    t_loss, t_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    v_loss, v_acc = validate(model, val_loader, criterion, device)
    
    # Store history
    history['train_loss'].append(t_loss)
    history['val_loss'].append(v_loss)
    history['train_acc'].append(t_acc)
    history['val_acc'].append(v_acc)
    
    print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {t_loss:.4f}, Acc: {t_acc:.2f}% | Val Loss: {v_loss:.4f}, Acc: {v_acc:.2f}%")

    # 4. Auto-Save the best model
    if v_acc > best_val_acc:
        best_val_acc = v_acc
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_block_a_model.pth"))
        print(f"--> Best model saved with {v_acc:.2f}% validation accuracy.")

print("--- Training Complete ---")
# 5. Final Visualization
plot_training_results(
    history['train_loss'], history['val_loss'], 
    history['train_acc'], history['val_acc'],
    save_path="outputs/block_a_curves.png"
)

visualize_predictions(model, test_loader, device)

best_model_path = os.path.join(SAVE_DIR, "best_block_a_model.pth")

if os.path.exists(best_model_path):
    print(f"\nLoading best model from {best_model_path} for evaluation...")
    
    # Load the saved state dictionary into our model
    model.load_state_dict(torch.load(best_model_path, map_location=device))
        
    plot_confusion_matrix(
        model=model, 
        loader=test_loader, 
        device=device, 
        classes=None, 
        save_path="outputs/block_a_confusion_matrix.png"
    )
else:
    print("Warning: Best model checkpoint was not found. Skipping confusion matrix.")