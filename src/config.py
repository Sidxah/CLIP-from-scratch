"""
Configuration file for CLIP training.

This file contains all hyperparameters and settings.
Modify these values to experiment with different configurations.
"""

import torch
from dataclasses import dataclass


@dataclass
class CLIPConfig:
    """
    All configuration parameters for CLIP.
    
    Using a dataclass makes it easy to:
    - See all parameters in one place
    - Pass configuration around
    - Save/load configurations
    """
    
    # ==================== DEVICE ====================
    # Automatically detect the best available device
    # - "cuda": NVIDIA GPU (fastest)
    # - "mps": Apple Silicon GPU (M1/M2/M3)
    # - "cpu": No GPU (slowest, but always works)
    device: str = "cuda" if torch.cuda.is_available() else \
                  "mps" if torch.backends.mps.is_available() else "cpu"
    
    # ==================== DATA ====================
    data_dir: str = "./data"           # Where to store/load data
    batch_size: int = 64               # Number of image-text pairs per batch
    num_workers: int = 4               # Parallel data loading threads
    
    # ==================== IMAGE ====================
    image_size: int = 224              # ResNet expects 224x224 images
    
    # ==================== TEXT ====================
    vocab_size: int = 49408            # CLIP's vocabulary size
    max_seq_length: int = 77           # Maximum tokens per caption
    
    # ==================== MODEL ====================
    embed_dim: int = 512               # Dimension of the shared embedding space
    
    # Image Encoder (ResNet)
    image_encoder_layers: tuple = (2, 2, 2, 2)  # ResNet-18 configuration
    
    # Text Encoder (Transformer)
    text_num_heads: int = 8            # Number of attention heads
    text_num_layers: int = 6           # Number of transformer blocks
    text_mlp_ratio: float = 4.0        # MLP hidden dim = embed_dim * mlp_ratio
    dropout: float = 0.1               # Dropout probability
    
    # ==================== TRAINING ====================
    epochs: int = 10                   # Number of training epochs
    learning_rate: float = 1e-4        # Initial learning rate
    weight_decay: float = 0.01         # L2 regularization strength
    warmup_steps: int = 500            # Learning rate warmup steps
    
    # Temperature for contrastive loss
    temperature: float = 0.07          # Lower = sharper softmax
    learnable_temperature: bool = True # Whether to learn temperature
    
    # ==================== LOGGING ====================
    log_every: int = 50                # Log every N batches
    save_every: int = 1                # Save checkpoint every N epochs
    checkpoint_dir: str = "./checkpoints"
    
    def __post_init__(self):
        """Print configuration after initialization."""
        print(f"🔧 CLIP Configuration:")
        print(f"   Device: {self.device}")
        print(f"   Batch size: {self.batch_size}")
        print(f"   Embedding dimension: {self.embed_dim}")
        print(f"   Learning rate: {self.learning_rate}")


# Create a default configuration
config = CLIPConfig()
