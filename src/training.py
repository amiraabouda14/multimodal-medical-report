"""Training module for medical report generation"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

__all__ = ["Trainer"]


class Trainer:
    """Trainer class for medical report generation models"""
    
    def __init__(
        self,
        model,
        train_dataloader,
        val_dataloader,
        optimizer=None,
        scheduler=None,
        device="cuda:0",
        output_dir="./models/checkpoints",
    ):
        """
        Initialize trainer
        
        Args:
            model: Model to train
            train_dataloader: Training data loader
            val_dataloader: Validation data loader
            optimizer: Optimizer (default: AdamW)
            scheduler: Learning rate scheduler
            device: Device to train on
            output_dir: Directory to save checkpoints
        """
        self.model = model.to(device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device
        self.output_dir = output_dir
        
        # Default optimizer
        if optimizer is None:
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=1e-4,
                weight_decay=0.01
            )
        self.optimizer = optimizer
        
        # Default scheduler
        if scheduler is None:
            total_steps = len(train_dataloader) * 10
            warmup_steps = int(0.1 * total_steps)
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        self.scheduler = scheduler
        
        # Create output directory
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        self.best_loss = float('inf')
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_dataloader, desc="Training")
        for batch in pbar:
            # Move to device
            pixel_values = batch['pixel_values'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids
            )
            
            loss = outputs.loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        return total_loss / len(self.train_dataloader)
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Validating"):
                pixel_values = batch['pixel_values'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids
                )
                
                total_loss += outputs.loss.item()
        
        return total_loss / len(self.val_dataloader)
    
    def train(self, num_epochs=10, save_best_only=True):
        """
        Train the model
        
        Args:
            num_epochs: Number of training epochs
            save_best_only: Only save best checkpoint
        """
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            
            # Save checkpoint
            if val_loss < self.best_loss or not save_best_only:
                self.best_loss = val_loss
                checkpoint_path = f"{self.output_dir}/model_epoch{epoch+1}.pt"
                torch.save(self.model.state_dict(), checkpoint_path)
                print(f"Saved checkpoint to {checkpoint_path}")
