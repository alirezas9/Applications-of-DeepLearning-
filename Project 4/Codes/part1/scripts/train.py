# scripts/train.py
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report
from utils.visualization import plot_and_save_metrics

def calculate_accuracy(preds, labels, pad_label_id=-100):
    """Calculates sequence accuracy while masking out the padding tokens."""
    max_preds = preds.argmax(dim=-1) 
    mask = (labels != pad_label_id) # True everywhere except padding
    
    correct = (max_preds == labels) & mask
    
    # Guard against empty masks to avoid division by zero
    if mask.sum().item() == 0:
        return 0.0
        
    return correct.sum().item() / mask.sum().item()

def train_model(model, train_loader, val_loader, config, id_to_tag, device, model_type='rnn'):
    """Trains the given network, creates evaluation summaries, and saves training curves."""
    
    pad_label_id = config.get('pad_label_id', -100)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_label_id) # Automatic loss masking
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(config['num_epochs']):
        # --- TRAINING ---
        model.train()
        train_loss, train_acc = 0.0, 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs.view(-1, outputs.shape[-1]), labels.view(-1))
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_acc += calculate_accuracy(outputs, labels, pad_label_id)
            
        history['train_loss'].append(train_loss / len(train_loader))
        history['train_acc'].append(train_acc / len(train_loader))
        
        # --- VALIDATION ---
        model.eval()
        val_loss, val_acc = 0.0, 0.0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                
                loss = criterion(outputs.view(-1, outputs.shape[-1]), labels.view(-1))
                val_loss += loss.item()
                val_acc += calculate_accuracy(outputs, labels, pad_label_id)
                
                all_preds.extend(outputs.argmax(dim=-1).view(-1).cpu().numpy())
                all_labels.extend(labels.view(-1).cpu().numpy())
                
        history['val_loss'].append(val_loss / len(val_loader))
        history['val_acc'].append(val_acc / len(val_loader))
        
        print(f"[{model_type.upper()}] Epoch {epoch+1:02d}/{config['num_epochs']} | "
              f"Train Loss: {history['train_loss'][-1]:.4f} | Train Acc: {history['train_acc'][-1]:.4f} | "
              f"Val Loss: {history['val_loss'][-1]:.4f} | Val Acc: {history['val_acc'][-1]:.4f}")

    # 1. Generate and save curves via the utils module
    plot_and_save_metrics(history, config['num_epochs'], model_type, save_dir='saved_models')
    
    # 2. Build Classification Report ignoring padded tokens
    valid_indices = [i for i, label in enumerate(all_labels) if label != pad_label_id]
    true_filtered = [all_labels[i] for i in valid_indices]
    pred_filtered = [all_preds[i] for i in valid_indices]
    
    # Dynamically extract names matching tags present in validation data
    present_classes = sorted(list(set(true_filtered)))
    target_names = [id_to_tag[i] for i in present_classes]
    
    print(f"\n=================== {model_type.upper()} CLASSIFICATION REPORT ===================")
    print(classification_report(true_filtered, pred_filtered, target_names=target_names, zero_division=0))
    print("========================================================================\n")
    
    # Save the model state dict for project completeness
    torch.save(model.state_dict(), f"saved_models/{model_type.lower()}_weights.pt")
    
    return history