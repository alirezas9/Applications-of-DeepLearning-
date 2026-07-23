import gzip
import pickle
import numpy as np

class Dataloader:
    def __init__(self):
        pass
    def load_data(data_path, preprocess='standardize'):
        """
        Parameters:
        data_path (str):  path to mnist.pkl.gz
        
        Returns:
        train_set, valid_set, test_set:  (X, y_onehot)

        """
        with gzip.open(data_path, 'rb') as f:
            train_set, valid_set, test_set = pickle.load(f, encoding='latin1')
        

        X_train, y_train = train_set
        X_valid, y_valid = valid_set
        X_test, y_test = test_set
        
        # preprocess: None, 'normalize', 'standardize'
        if preprocess == 'normalize':
            X_train = X_train / 255.0
            X_valid = X_valid / 255.0
            X_test = X_test / 255.0
        elif preprocess == 'standardize':
            mean = np.mean(X_train, axis=0, keepdims=True)
            std = np.std(X_train, axis=0, keepdims=True)
            std = np.where(std == 0, 1, std)  
            X_train = (X_train - mean) / std
            X_valid = (X_valid - mean) / std
            X_test = (X_test - mean) / std
        else:
            pass


        # One-hot encoding
        def to_onehot(labels, num_classes=10):
            return np.eye(num_classes)[labels.astype(int)]
        
        y_train_onehot = to_onehot(y_train)
        y_valid_onehot = to_onehot(y_valid)
        y_test_onehot = to_onehot(y_test)
        
        return (X_train, y_train_onehot), (X_valid, y_valid_onehot), (X_test, y_test_onehot)