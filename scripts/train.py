"""
Training script for medical report generation
Usage: python scripts/train.py --config configs/training_config.yaml
"""

import argparse
import yaml
import torch
from torch.utils.data import DataLoader
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import BLIP2WithLoRA, LLaVAMedWithLoRA
from src.data import MedicalDataset
from src.training import Trainer


def load_config(config_path):
    """Load YAML configuration"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="Train medical report generation model")
    parser.add_argument("--config", type=str, default="configs/training_config.yaml")
    parser.add_argument("--output_dir", type=str, default="./models/checkpoints")
    parser.add_argument("--device", type=str, default="cuda:0")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    print("Configuration loaded:")
    print(yaml.dump(config))
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize model
    model_type = config['model']['architecture']
    print(f"\nInitializing {model_type} model with LoRA...")
    
    if model_type == "blip2":
        model = BLIP2WithLoRA(
            pretrained_model=config['model']['pretrained_model_name'],
            lora_rank=config['lora']['rank'],
            lora_alpha=config['lora']['lora_alpha'],
            lora_dropout=config['lora']['lora_dropout'],
            target_modules=config['lora']['target_modules'],
        )
    elif model_type == "llava_med":
        model = LLaVAMedWithLoRA(
            pretrained_model=config['model']['pretrained_model_name'],
            lora_rank=config['lora']['rank'],
            lora_alpha=config['lora']['lora_alpha'],
            lora_dropout=config['lora']['lora_dropout'],
            target_modules=config['lora']['target_modules'],
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    print(f"Model initialized with {model.get_trainable_params():,} trainable parameters")
    
    # Load data (placeholder - implement actual data loading)
    print("\nLoading datasets...")
    print(f"Train data: {config['data']['train_dir']}")
    print(f"Val data: {config['data']['val_dir']}")
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    # Initialize trainer (with dummy dataloaders for demo)
    trainer = Trainer(
        model=model,
        train_dataloader=None,
        val_dataloader=None,
        optimizer=optimizer,
        device=args.device,
        output_dir=args.output_dir,
    )
    
    print("\n" + "="*50)
    print("Training Configuration Summary")
    print("="*50)
    print(f"Model: {model_type}")
    print(f"Trainable Parameters: {model.get_trainable_params():,}")
    print(f"Batch Size: {config['training']['batch_size']}")
    print(f"Learning Rate: {config['training']['learning_rate']}")
    print(f"Epochs: {config['training']['num_epochs']}")
    print(f"Device: {args.device}")
    print("="*50)
    
    print("\nTo start training with actual data, ensure:")
    print("1. Place training data in:", config['data']['train_dir'])
    print("2. Place validation data in:", config['data']['val_dir'])
    print("3. Format: image_path\\treport_text")


if __name__ == "__main__":
    main()
