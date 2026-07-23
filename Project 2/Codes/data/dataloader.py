import sys 
import os
import gzip
import pickle
import torch
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# Part 1: The Manual Dataset Implementation
class PersianMNISTDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 1. Get image and label
        image = self.images[idx].reshape(28, 28)
        
        # 2. Ensure format is uint8 for PIL compatibility
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
            
        label = int(self.labels[idx])

        # 3. Convert to PIL to use torchvision augmentations
        image = Image.fromarray(image)

        # 4. Apply manual augmentations (Q1 Requirement)
        if self.transform:
            image = self.transform(image)

        return image, label

# Part 2: The Loader Manager
class PersianMNISTDataModule:
    def __init__(self, file_path, batch_size=64):
        self.file_path = file_path
        self.batch_size = batch_size
        
        # Define Augmentations here
        self.train_transform = transforms.Compose([
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        self.eval_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def setup(self):
        # Load the raw d ata
        with gzip.open(self.file_path, 'rb') as f:
            train_set, val_set, test_set = pickle.load(f, encoding='latin1')

        # Create the manual Dataset instances
        self.train_ds = PersianMNISTDataset(train_set[0], train_set[1], transform=self.train_transform)
        self.val_ds = PersianMNISTDataset(val_set[0], val_set[1], transform=self.eval_transform)
        self.test_ds = PersianMNISTDataset(test_set[0], test_set[1], transform=self.eval_transform)

    def get_loaders(self):
        # Instantiate the PyTorch DataLoader class
        train_loader = DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False)
        test_loader = DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader
    
class FashionMNIST(Dataset):
    def __init__(self, images_path, labels_path, transform=None):
        with gzip.open(images_path, 'rb') as f:
            magic = np.frombuffer(f.read(4), '>i4')[0]
            num_images = np.frombuffer(f.read(4), '>i4')[0]
            rows = np.frombuffer(f.read(4), '>i4')[0]
            cols = np.frombuffer(f.read(4), '>i4')[0]
            self.images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num_images, rows, cols)
        
        with gzip.open(labels_path, 'rb') as f:
            magic = np.frombuffer(f.read(4), '>i4')[0]
            num_labels = np.frombuffer(f.read(4), '>i4')[0]
            self.labels = np.frombuffer(f.read(), dtype=np.uint8)
        
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx]  # (28,28) uint8
        label = int(self.labels[idx])
        if self.transform:
            img = torch.from_numpy(img).float().unsqueeze(0) / 255.0  
            if self.transform.get('normalize'):
                mean, std = self.transform['normalize']
                img = (img - mean) / std
        else:
            img = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        return img, label