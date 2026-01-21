"""
Dataset module for CLIP training.

This module handles loading and preprocessing image-text pairs
for training the CLIP model.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from typing import List, Dict, Callable, Optional
import pandas as pd


class CLIPDataset(Dataset):
    """
    Dataset for CLIP training.
    
    Loads image-text pairs and applies necessary transforms.
    
    Expected data format:
        data_dir/
        ├── images/
        │   ├── image_001.jpg
        │   ├── image_002.jpg
        │   └── ...
        └── captions.csv  (columns: image, caption)
    
    Args:
        image_paths: List of paths to images
        captions: List of captions (same order as images)
        transform: Image transformation pipeline
        tokenizer: Text tokenizer (converts text to token IDs)
        max_length: Maximum sequence length for text
    """
    
    def __init__(
        self,
        image_paths: List[str],
        captions: List[str],
        transform: Callable,
        tokenizer: Callable,
        max_length: int = 77
    ):
        assert len(image_paths) == len(captions), \
            f"Number of images ({len(image_paths)}) must match captions ({len(captions)})"
        
        self.image_paths = image_paths
        self.captions = captions
        self.transform = transform
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single image-text pair.
        
        Args:
            idx: Index of the pair
            
        Returns:
            Dictionary with:
            - 'image': Transformed image tensor (3, 224, 224)
            - 'input_ids': Token IDs (max_length,)
        """
        # Load and transform image
        image = Image.open(self.image_paths[idx]).convert('RGB')
        image = self.transform(image)
        
        # Tokenize caption
        tokens = self.tokenizer(
            self.captions[idx],
            padding='max_length',
            max_length=self.max_length,
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'image': image,
            'input_ids': tokens['input_ids'].squeeze(0)
        }


def get_transforms(image_size: int = 224, is_training: bool = True) -> transforms.Compose:
    """
    Get image transformation pipeline.
    
    Training transforms include augmentation (random crop, flip).
    Validation transforms are deterministic (center crop).
    
    Args:
        image_size: Target image size
        is_training: Whether to use training augmentations
        
    Returns:
        torchvision.transforms.Compose
    """
    # ImageNet normalization values (CLIP was trained with these)
    normalize = transforms.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711]
    )
    
    if is_training:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.8, 1.0),  # Random crop between 80-100% of image
                ratio=(0.9, 1.1)   # Slight aspect ratio variation
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1
            ),
            transforms.ToTensor(),
            normalize
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),  # Resize to ~256
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize
        ])


def load_flickr30k(data_dir: str, split: str = 'train') -> tuple:
    """
    Load Flickr30k dataset.
    
    Args:
        data_dir: Path to Flickr30k directory
        split: 'train', 'val', or 'test'
        
    Returns:
        image_paths: List of image paths
        captions: List of captions
    """
    # Load annotations
    captions_file = os.path.join(data_dir, 'results.csv')
    
    if os.path.exists(captions_file):
        df = pd.read_csv(captions_file, sep='|')
        df.columns = [c.strip() for c in df.columns]
    else:
        # Try alternative format
        captions_file = os.path.join(data_dir, 'captions.csv')
        df = pd.read_csv(captions_file)
    
    image_paths = []
    captions = []
    
    for _, row in df.iterrows():
        image_name = row['image_name'].strip() if 'image_name' in row else row['image'].strip()
        caption = row['comment'].strip() if 'comment' in row else row['caption'].strip()
        
        image_path = os.path.join(data_dir, 'flickr30k_images', image_name)
        if not os.path.exists(image_path):
            image_path = os.path.join(data_dir, 'images', image_name)
        
        if os.path.exists(image_path):
            image_paths.append(image_path)
            captions.append(caption)
    
    print(f"Loaded {len(image_paths)} image-caption pairs from {split}")
    
    return image_paths, captions


def create_dummy_dataset(num_samples: int = 100) -> tuple:
    """
    Create a dummy dataset for testing.
    
    Args:
        num_samples: Number of samples to create
        
    Returns:
        image_paths: List of dummy paths
        captions: List of dummy captions
    """
    image_paths = [f"dummy_image_{i}.jpg" for i in range(num_samples)]
    captions = [f"A photo of object number {i}" for i in range(num_samples)]
    
    return image_paths, captions


class DummyDataset(Dataset):
    """
    Dummy dataset for testing (no actual images needed).
    """
    
    def __init__(self, num_samples: int = 100, max_length: int = 77):
        self.num_samples = num_samples
        self.max_length = max_length
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Random image tensor
        image = torch.randn(3, 224, 224)
        
        # Random token IDs
        input_ids = torch.randint(0, 49408, (self.max_length,))
        
        return {
            'image': image,
            'input_ids': input_ids
        }


def get_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4
) -> DataLoader:
    """
    Create a DataLoader for the dataset.
    
    Args:
        dataset: The dataset to load from
        batch_size: Number of samples per batch
        shuffle: Whether to shuffle the data
        num_workers: Number of parallel data loading workers
        
    Returns:
        DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,  # Faster GPU transfer
        drop_last=True    # Drop incomplete batches (important for contrastive)
    )


# ==================== TESTING ====================
if __name__ == "__main__":
    print("Testing Dataset...")
    
    # Test dummy dataset
    dataset = DummyDataset(num_samples=100)
    dataloader = get_dataloader(dataset, batch_size=8)
    
    batch = next(iter(dataloader))
    print(f"✅ Image shape:     {batch['image'].shape}")
    print(f"✅ Input IDs shape: {batch['input_ids'].shape}")
    print(f"✅ Num batches:     {len(dataloader)}")
