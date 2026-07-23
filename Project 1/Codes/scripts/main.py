import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import train
from evaluate import evaluate

if __name__ == '__main__':
    print("=== step 1: Training===")
    model, history, cm = train(config_path='config/config.yaml', save_dir='models/saved_models')
    
    print("\n=== Step 2 : evaluation on test set ===")
    evaluate(model, config_path='config/config.yaml')