import numpy as np
import yaml
import pickle

class MLP:
    def __init__(self, config_path='config/config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        model_cfg = self.config['model']
        self.input_size = model_cfg['input_size']
        self.hidden_layers = model_cfg['hidden_layers'] 
        self.output_size = model_cfg['output_size']
        self.hidden_activation = model_cfg.get('hidden_activation', 'relu')
        self.output_activation = model_cfg.get('output_activation', 'softmax')
        

        init_cfg = self.config['training']
        self.init_mean = init_cfg.get('init_mean', 0.0)
        self.init_std = init_cfg.get('init_std', 0.1)


        layer_sizes = [self.input_size] + self.hidden_layers + [self.output_size]
        self.num_layers = len(layer_sizes) - 1
        self.weights = []
        self.biases = []
        for i in range(self.num_layers):
            w = np.random.normal(self.init_mean, self.init_std,
                                 (layer_sizes[i], layer_sizes[i+1]))
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def _activation(self, z, name):
        if name == 'relu':
            return np.maximum(0, z)
        elif name == 'sigmoid':
            return 1 / (1 + np.exp(-z))
        elif name == 'tanh':
            return np.tanh(z)
        elif name == 'softmax':
            exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
            return exp_z / np.sum(exp_z, axis=1, keepdims=True)
        elif name == 'linear':
            return z
        else:
            raise ValueError(f"Activation '{name}' not supported")
    
    def _activation_derivative(self, a, name):
        if name == 'relu':
            return (a > 0).astype(float)
        elif name == 'sigmoid':
            return a * (1 - a)
        elif name == 'tanh':
            return 1 - a**2
        elif name == 'linear':
            return np.ones_like(a)
        else:
            raise ValueError(f"Derivative for '{name}' not implemented here")
    
    def forward(self, X):
        """
        forward propagation

        X: (batch_size, input_size)
        out: (batch_size, output_size)

        """
        self.cache = []  
        a = X
        for i in range(self.num_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i == self.num_layers - 1:  
                a_next = self._activation(z, self.output_activation)
            else:
                a_next = self._activation(z, self.hidden_activation)
            self.cache.append((z, a_next))
            a = a_next
        return a
    
    def backward(self, X, y, output, loss='cross_entropy'):
        """
        backpropagation and gradients

        X: input (batch_size, input_size)
        y: one-hot (batch_size, output_size)
        output: output from forward propagation
        loss: 'cross_entropy' or 'mse'
        out: grads_w, grads_b
        """
        batch_size = X.shape[0]
        grads_w = [np.zeros_like(w) for w in self.weights]
        grads_b = [np.zeros_like(b) for b in self.biases]
        
        if loss == 'cross_entropy':
            # softmax + cross-entropy: dL/dz = output - y
            if self.output_activation == 'softmax':
                delta = output - y
            else:
                raise NotImplementedError("Cross-entropy only supported with softmax output")
        elif loss == 'mse':
            # MSE: dL/da = (output - y) / batch_size
            dL_da = (output - y) / batch_size
            z_last, a_last = self.cache[-1]
            da_dz = self._activation_derivative(a_last, self.output_activation)
            delta = dL_da * da_dz
        else:
            raise ValueError(f"Loss '{loss}' not supported")
        

        for i in reversed(range(self.num_layers)):
            z, a = self.cache[i]
            if i != self.num_layers - 1:
                delta = (delta @ self.weights[i+1].T) * self._activation_derivative(a, self.hidden_activation)
            
            if i == 0:
                a_prev = X
            else:
                a_prev = self.cache[i-1][1]
            grads_w[i] = a_prev.T @ delta / batch_size
            grads_b[i] = np.sum(delta, axis=0, keepdims=True) / batch_size
        
        return grads_w, grads_b
    
    def update(self, grads_w, grads_b, learning_rate, optimizer='sgd', momentum=0.9, velocity_w=None, velocity_b=None):
        """
        updating wheights
        """
        if optimizer == 'sgd':
            for i in range(self.num_layers):
                self.weights[i] -= learning_rate * grads_w[i]
                self.biases[i] -= learning_rate * grads_b[i]
            return None, None
        elif optimizer == 'sgd_momentum':
            if velocity_w is None:
                velocity_w = [np.zeros_like(w) for w in self.weights]
                velocity_b = [np.zeros_like(b) for b in self.biases]
            for i in range(self.num_layers):
                velocity_w[i] = momentum * velocity_w[i] - learning_rate * grads_w[i]
                velocity_b[i] = momentum * velocity_b[i] - learning_rate * grads_b[i]
                self.weights[i] += velocity_w[i]
                self.biases[i] += velocity_b[i]
            return velocity_w, velocity_b
        else:
            raise ValueError(f"Optimizer '{optimizer}' not supported")
        

    def save_weights(self, filepath):
        save_dict = {}
        for i, w in enumerate(self.weights):
            save_dict[f'weight_{i}'] = w
        for i, b in enumerate(self.biases):
            save_dict[f'bias_{i}'] = b
        np.savez(filepath, **save_dict)

    def load_weights(self, filepath):
        data = np.load(filepath, allow_pickle=True)
        self.weights = []
        self.biases = []
        i = 0
        while f'weight_{i}' in data:
            self.weights.append(data[f'weight_{i}'])
            self.biases.append(data[f'bias_{i}'])
            i += 1
        self.num_layers = len(self.weights)