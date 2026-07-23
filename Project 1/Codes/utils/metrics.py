import numpy as np

def cross_entropy_loss(y_pred, y_true):
    """
    y_pred: (batch_size, num_classes) - softmax output
    y_true: (batch_size, num_classes) - one-hot
    """
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

def mse_loss(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)

def accuracy(y_pred, y_true):
    pred_classes = np.argmax(y_pred, axis=1)
    true_classes = np.argmax(y_true, axis=1)
    return np.mean(pred_classes == true_classes)

def confusion_matrix(y_true, y_pred, num_classes=10):
    """
    y_true, y_pred: 1-D array of classes
    return: (num_classes, num_classes)
    """
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def per_class_accuracy(y_true, y_pred, num_classes=10):
    cm = confusion_matrix(y_true, y_pred, num_classes)
    per_class_acc = []
    for i in range(num_classes):
        total_true = np.sum(cm[i, :])
        if total_true > 0:
            acc = cm[i, i] / total_true
        else:
            acc = 0.0
        per_class_acc.append(acc)
    return per_class_acc