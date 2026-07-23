import sys
import os
import numpy as np
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataloader import Dataloader
from models.model import MLP
from utils.metrics import cross_entropy_loss, accuracy, confusion_matrix
from utils.visualization import plot_confusion_matrix, plot_misclassified_samples 
from utils.metrics import per_class_accuracy


def evaluate(model, config_path='config/config.yaml'):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    # data
    data_path = config['data']['data_path']
    preprocess = config['data'].get('preprocess', 'standardize')
    (_, _), (_, _), (X_test, y_test) = Dataloader.load_data(data_path, preprocess=preprocess)
        
    # evaluation on test
    test_output = model.forward(X_test)
    test_loss = cross_entropy_loss(test_output, y_test)
    test_acc = accuracy(test_output, y_test)
    
    # per class accuracy
    test_pred_classes = np.argmax(test_output, axis=1)
    test_true_classes = np.argmax(y_test, axis=1)
    acc_per_class = per_class_accuracy(test_true_classes, test_pred_classes, num_classes=10)


    print(f"Evaluation results on test set")
    print(f"Loss: {test_loss:.4f}")
    print(f"Accuracy: {test_acc:.4f}")

    print("accuracy on each class: ")
    for i, acc in enumerate(acc_per_class):
        print(f"  class {i}: {acc:.4f} ({acc*100:.2f}%)")
    
    # confusion matrix
    test_pred_classes = np.argmax(test_output, axis=1)
    test_true_classes = np.argmax(y_test, axis=1)
    cm = confusion_matrix(test_true_classes, test_pred_classes, num_classes=10)
    
    plot_confusion_matrix(cm, class_names=[str(i) for i in range(10)], save_path='plots/test_confusion_matrix.png')
    
    misclassified_indices = np.where(test_pred_classes != test_true_classes)[0]
    print(f"\n # of misclassiffied samples: {len(misclassified_indices)} of {len(test_true_classes)}")
    
    if len(misclassified_indices) > 0:
         (_, _), (_, _), (X_test_raw, _) = Dataloader.load_data(
            data_path=config['data']['data_path'],
            preprocess=None  
        )
    plot_misclassified_samples(
    X=X_test_raw,
    y_true=test_true_classes,
    y_pred=test_pred_classes,
    misclassified_indices=misclassified_indices,
    save_path='plots/misclassified_samples.png',
    num_samples=10
    )
    return test_loss, test_acc, cm

if __name__ == '__main__':
    evaluate()