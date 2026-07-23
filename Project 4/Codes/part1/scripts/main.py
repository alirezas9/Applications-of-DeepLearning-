# scripts/main.py
import sys
import os
import yaml
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset

# Resolve relative paths dynamically
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.dataloader import Vocab, NERDataset, collate_fn
from models.model import NEREncoder
from scripts.train import train_model

def load_config(config_path):
    """Helper to safely parse yaml files."""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[SYSTEM] Active Hardware Device: {device}")
    
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
    config = load_config(config_path)
    
    print("[DATA] Loading CoNLL2003 Corpus...")
    dataset = load_dataset("conll2003")
    
    tag_list = dataset['train'].features['ner_tags'].feature.names
    tag_to_id = {tag: i for i, tag in enumerate(tag_list)}
    id_to_tag = {i: tag for tag, i in tag_to_id.items()}
    num_classes = len(tag_list)
    
    print("[DATA] Building Vocabulary (Cutoff frequency = 5)...")
    vocab = Vocab(cutoff=config['cutoff_freq'])
    vocab.build_vocab(dataset['train']['tokens'])
    
    print("[DATA] Generating DataLoader instances with Dynamic Padding...")
    train_dataset = NERDataset(dataset['train'], vocab, tag_to_id)
    val_dataset = NERDataset(dataset['validation'], vocab, tag_to_id)
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], 
                            shuffle=False, collate_fn=collate_fn)
    
    # Sequentially execute parts A, B, and C to generate all plots and reports
    architectures = ['rnn', 'lstm', 'gru']
    
    for arch in architectures:
        print(f"\n[PIPELINE] Initializing Bidirectional {arch.upper()} Layout...")
        model = NEREncoder(
            vocab_size=len(vocab),
            num_classes=num_classes,
            embed_size=config['embedding_size'],
            hidden_size=config['hidden_size'],
            rnn_type=arch,
            pad_idx=vocab.get_id('<pad>')
        ).to(device)
        
        train_model(model, train_loader, val_loader, config, id_to_tag, device, model_type=arch)

if __name__ == '__main__':
    main()