import sys
import os
import numpy as np
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataloader import Dataloader
from models.model import MLP
from utils.metrics import cross_entropy_loss, accuracy, confusion_matrix
from utils.visualization import plot_history, plot_confusion_matrix

def train(config_path='config/config.yaml', save_dir='models/saved_models'):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    data_path = config['data']['data_path']
    preprocess = config['data'].get('preprocess', 'standardize')
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = Dataloader.load_data(data_path, preprocess=preprocess)
    
    model = MLP(config_path=config_path)
    
    epochs = config['training']['epochs']
    batch_size = config['training']['batch_size']
    lr = config['training']['learning_rate']
    optimizer = config['training']['optimizer']
    momentum = config['training'].get('momentum', 0.9)
    
    num_samples = X_train.shape[0]
    num_batches = int(np.ceil(num_samples / batch_size))
    velocity_w, velocity_b = None, None
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    print("start training...")
    for epoch in range(epochs):
        indices = np.random.permutation(num_samples)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]
        
        epoch_loss = 0.0
        epoch_acc = 0.0
        
        for batch in range(num_batches):
            start = batch * batch_size
            end = min(start + batch_size, num_samples)
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]
            
            # Forward
            output = model.forward(X_batch)
            loss = cross_entropy_loss(output, y_batch)
            acc = accuracy(output, y_batch)
            
            # Backward
            grads_w, grads_b = model.backward(X_batch, y_batch, output, loss='cross_entropy')
            
            # Update
            velocity_w, velocity_b = model.update(grads_w, grads_b, lr, optimizer, momentum, velocity_w, velocity_b)
            
            batch_len = end - start
            epoch_loss += loss * batch_len
            epoch_acc += acc * batch_len
        
        epoch_loss /= num_samples
        epoch_acc /= num_samples
        
        # validation
        val_output = model.forward(X_val)
        val_loss = cross_entropy_loss(val_output, y_val)
        val_acc = accuracy(val_output, y_val)
        
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(epoch_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1:3d}/{epochs} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
    
    # save model
    os.makedirs(save_dir, exist_ok=True)
    model.save_weights(os.path.join(save_dir, 'model_weights.pkl'))
    
    # confusion matrix
    val_pred_classes = np.argmax(val_output, axis=1)
    val_true_classes = np.argmax(y_val, axis=1)
    cm = confusion_matrix(val_true_classes, val_pred_classes, num_classes=10)

    # plots    
    plot_history(history, save_path='plots/history.png')
    plot_confusion_matrix(cm, class_names=[str(i) for i in range(10)], save_path='plots/confusion_matrix.png')
    
    # evaluation on test
    test_output = model.forward(X_test)
    test_loss = cross_entropy_loss(test_output, y_test)
    test_acc = accuracy(test_output, y_test)
    print(f"\n Loss = {test_loss:.4f}, Accuracy = {test_acc:.4f}")
    
    return model, history, cm

if __name__ == '__main__':
    train()