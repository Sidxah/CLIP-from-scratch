"""
Training module for CLIP.

This module implements the complete training pipeline including:
- Training loop
- Learning rate scheduling
- Checkpointing
- Logging
"""

import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Optional, Dict
import json
from datetime import datetime


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int
):
    """
    Create a learning rate scheduler with linear warmup and cosine decay.
    
    Why warmup?
    - At the start, model weights are random
    - Large learning rates can cause unstable training
    - Warmup gradually increases LR, allowing model to "warm up"
    
    Why cosine decay?
    - Smoothly decreases LR over training
    - Better than step decay (no sudden drops)
    - Model can fine-tune with small LR at the end
    
    Learning rate schedule:
        |     /\
        |    /  \
        |   /    \__
        |  /         \__
        | /              \___
        |/_____________________
        warmup    cosine decay
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            # Linear warmup: 0 → 1
            return float(current_step) / float(max(1, num_warmup_steps))
        else:
            # Cosine decay: 1 → 0
            progress = float(current_step - num_warmup_steps) / \
                      float(max(1, num_training_steps - num_warmup_steps))
            return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159)).item()))
    
    return LambdaLR(optimizer, lr_lambda)


class Trainer:
    """
    CLIP Trainer.
    
    Handles the complete training process including:
    - Optimization (AdamW with weight decay)
    - Learning rate scheduling (warmup + cosine decay)
    - Gradient clipping (prevents exploding gradients)
    - Checkpointing (save/resume training)
    - Logging (track loss, learning rate, etc.)
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 500,
        max_grad_norm: float = 1.0,
        device: str = 'cuda',
        checkpoint_dir: str = './checkpoints',
        log_every: int = 50
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.log_every = log_every
        self.max_grad_norm = max_grad_norm
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Optimizer: AdamW (Adam with decoupled weight decay)
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.98),  # CLIP uses 0.98 for beta2
            eps=1e-6
        )
        
        # Learning rate scheduler
        total_steps = len(train_loader) * 10  # Will be updated in train()
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_loss = float('inf')
        self.history = {'train_loss': [], 'val_loss': [], 'learning_rate': []}
    
    def train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            images = batch['image'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            
            # Forward pass
            loss, logits = self.model(images, input_ids)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (prevents exploding gradients)
            if self.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )
            
            # Update weights
            self.optimizer.step()
            self.scheduler.step()
            
            # Track metrics
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            
            # Logging
            if batch_idx % self.log_every == 0:
                lr = self.scheduler.get_last_lr()[0]
                temp = (1 / self.model.logit_scale.exp()).item()
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'lr': f'{lr:.2e}',
                    'temp': f'{temp:.3f}'
                })
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    @torch.no_grad()
    def validate(self) -> float:
        """
        Validate the model.
        
        Returns:
            Average validation loss
        """
        if self.val_loader is None:
            return 0.0
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            images = batch['image'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            
            loss, _ = self.model(images, input_ids)
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def train(self, num_epochs: int):
        """
        Train the model for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
        """
        print(f"🚀 Starting training on {self.device}")
        print(f"   Epochs: {num_epochs}")
        print(f"   Batches per epoch: {len(self.train_loader)}")
        print(f"   Total steps: {num_epochs * len(self.train_loader)}")
        print()
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            self.history['learning_rate'].append(self.scheduler.get_last_lr()[0])
            
            # Validate
            val_loss = self.validate()
            self.history['val_loss'].append(val_loss)
            
            # Print summary
            print(f"\n📊 Epoch {epoch + 1}/{num_epochs}")
            print(f"   Train Loss: {train_loss:.4f}")
            if val_loss > 0:
                print(f"   Val Loss:   {val_loss:.4f}")
            
            # Save checkpoint
            is_best = val_loss < self.best_loss if val_loss > 0 else train_loss < self.best_loss
            if is_best:
                self.best_loss = val_loss if val_loss > 0 else train_loss
            
            self.save_checkpoint(is_best=is_best)
            print()
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'history': self.history
        }
        
        # Save latest
        path = os.path.join(self.checkpoint_dir, 'checkpoint_latest.pt')
        torch.save(checkpoint, path)
        
        # Save best
        if is_best:
            path = os.path.join(self.checkpoint_dir, 'checkpoint_best.pt')
            torch.save(checkpoint, path)
            print(f"   💾 Saved best checkpoint (loss: {self.best_loss:.4f})")
        
        # Save epoch checkpoint
        path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{self.epoch + 1}.pt')
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_loss = checkpoint['best_loss']
        self.history = checkpoint['history']
        
        print(f"✅ Loaded checkpoint from epoch {self.epoch + 1}")


def train_clip(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    num_epochs: int = 10,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 500,
    device: str = 'cuda',
    checkpoint_dir: str = './checkpoints'
) -> nn.Module:
    """
    Train CLIP model (convenience function).
    
    Args:
        model: CLIP model
        train_loader: Training data loader
        val_loader: Optional validation data loader
        num_epochs: Number of epochs
        learning_rate: Initial learning rate
        weight_decay: L2 regularization
        warmup_steps: Number of warmup steps
        device: Device to train on
        checkpoint_dir: Where to save checkpoints
        
    Returns:
        Trained model
    """
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        device=device,
        checkpoint_dir=checkpoint_dir
    )
    
    trainer.train(num_epochs)
    
    return model


# ==================== TESTING ====================
if __name__ == "__main__":
    from model import CLIP
    from dataset import DummyDataset, get_dataloader
    
    print("Testing Trainer...")
    
    # Create model
    model = CLIP(embed_dim=256, text_num_heads=4, text_num_layers=2)
    
    # Create dummy data
    dataset = DummyDataset(num_samples=64)
    train_loader = get_dataloader(dataset, batch_size=8)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        device='cpu',
        checkpoint_dir='./test_checkpoints'
    )
    
    # Train for 1 epoch
    loss = trainer.train_epoch()
    print(f"✅ Training completed. Final loss: {loss:.4f}")
