"""
CLIP from Scratch - A Complete Implementation for Learning

This package contains all components needed to train CLIP:
- ImageEncoder: ResNet-based image encoder
- TextEncoder: Transformer-based text encoder  
- CLIP: Complete model with contrastive loss
- Training utilities
- Zero-shot evaluation

Author: Sid Ahmed Bouamama
GitHub: https://github.com/Sidxah
"""

from .config import CLIPConfig
from .image_encoder import ImageEncoder, ResidualBlock
from .text_encoder import TextEncoder, MultiHeadAttention, TransformerBlock
from .model import CLIP
from .dataset import CLIPDataset, get_transforms, get_dataloader
from .train import Trainer, train_clip
from .evaluate import ZeroShotClassifier, CIFAR10_CLASSES

__version__ = "1.0.0"
__author__ = "Sid Ahmed Bouamama"
__email__ = "sidahmedbouamama@gmail.com"

__all__ = [
    'CLIPConfig',
    'ImageEncoder',
    'TextEncoder',
    'CLIP',
    'CLIPDataset',
    'get_transforms',
    'get_dataloader',
    'Trainer',
    'train_clip',
    'ZeroShotClassifier',
    'CIFAR10_CLASSES'
]
