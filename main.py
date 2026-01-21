"""
Main script to train CLIP from scratch.

Usage:
    python main.py --epochs 10 --batch_size 64
    
For testing with dummy data:
    python main.py --dummy --epochs 2
"""

import argparse
import torch
from transformers import CLIPTokenizer

from src.config import CLIPConfig
from src.model import CLIP
from src.dataset import (
    CLIPDataset, 
    DummyDataset, 
    get_transforms, 
    get_dataloader,
    load_flickr30k
)
from src.train import Trainer
from src.evaluate import ZeroShotClassifier, CIFAR10_CLASSES


def parse_args():
    parser = argparse.ArgumentParser(description='Train CLIP from scratch')
    
    # Data
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Path to dataset directory')
    parser.add_argument('--dummy', action='store_true',
                        help='Use dummy data for testing')
    
    # Model
    parser.add_argument('--embed_dim', type=int, default=512,
                        help='Embedding dimension')
    parser.add_argument('--text_layers', type=int, default=6,
                        help='Number of transformer layers')
    parser.add_argument('--text_heads', type=int, default=8,
                        help='Number of attention heads')
    
    # Training
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    
    # Device
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/mps/cpu)')
    
    # Checkpointing
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # ==================== DEVICE ====================
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    
    print(f"🖥️  Using device: {device}")
    print()
    
    # ==================== TOKENIZER ====================
    print("📝 Loading tokenizer...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    print(f"   Vocabulary size: {tokenizer.vocab_size}")
    print()
    
    # ==================== DATA ====================
    print("📦 Loading data...")
    
    if args.dummy:
        print("   Using dummy data for testing")
        train_dataset = DummyDataset(num_samples=256)
    else:
        transform = get_transforms(image_size=224, is_training=True)
        
        try:
            image_paths, captions = load_flickr30k(args.data_dir)
            train_dataset = CLIPDataset(
                image_paths=image_paths,
                captions=captions,
                transform=transform,
                tokenizer=tokenizer
            )
        except Exception as e:
            print(f"   ⚠️ Could not load dataset: {e}")
            print("   Using dummy data instead")
            train_dataset = DummyDataset(num_samples=256)
    
    train_loader = get_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )
    
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Batches per epoch: {len(train_loader)}")
    print()
    
    # ==================== MODEL ====================
    print("🏗️  Building model...")
    
    model = CLIP(
        embed_dim=args.embed_dim,
        text_num_heads=args.text_heads,
        text_num_layers=args.text_layers
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    image_params = sum(p.numel() for p in model.image_encoder.parameters())
    text_params = sum(p.numel() for p in model.text_encoder.parameters())
    
    print(f"   Total parameters:    {total_params:,}")
    print(f"   Image encoder:       {image_params:,}")
    print(f"   Text encoder:        {text_params:,}")
    print()
    
    # ==================== TRAINING ====================
    print("🚀 Starting training...")
    print()
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train(num_epochs=args.epochs)
    
    # ==================== EVALUATION ====================
    print("\n📊 Evaluating zero-shot performance...")
    
    try:
        from src.evaluate import evaluate_on_cifar10
        accuracy = evaluate_on_cifar10(model, tokenizer, device=device)
    except Exception as e:
        print(f"   ⚠️ Could not evaluate: {e}")
    
    print("\n✅ Training complete!")
    print(f"   Checkpoints saved to: {args.checkpoint_dir}")


if __name__ == '__main__':
    main()
