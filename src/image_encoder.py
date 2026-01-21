"""
Image Encoder for CLIP.

This module implements a ResNet-based image encoder that converts
images into fixed-size embedding vectors.

Architecture:
    Image (3, 224, 224) → ResNet → Vector (embed_dim,)
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    A Residual Block with skip connection.
    
    The key insight of ResNet: instead of learning H(x) directly,
    we learn the residual F(x) = H(x) - x, then compute H(x) = F(x) + x.
    
    Why this works:
    - If the block has nothing useful to learn, F(x) can be 0
    - Then H(x) = 0 + x = x (identity, passes input unchanged)
    - Gradients can flow directly through the skip connection
    - Allows training much deeper networks (50, 101, 152 layers!)
    
    Architecture:
        x ──┬── Conv → BN → ReLU → Conv → BN ──┬── (+) → ReLU → output
            │                                   │
            └───────── skip connection ─────────┘
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        stride: Convolution stride (2 = halve spatial dimensions)
    """
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        
        # Main path: two 3x3 convolutions
        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.relu = nn.ReLU(inplace=True)
        
        # Skip connection: adjust dimensions if needed
        # If stride > 1 or channels change, we need a 1x1 conv
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.skip = nn.Identity()  # No change needed
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with residual connection.
        
        Args:
            x: Input tensor of shape (batch, in_channels, H, W)
            
        Returns:
            Output tensor of shape (batch, out_channels, H', W')
            where H' = H/stride, W' = W/stride
        """
        # Save input for skip connection
        identity = self.skip(x)
        
        # Main path
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Add skip connection (the magic of ResNet!)
        out = out + identity
        out = self.relu(out)
        
        return out


class ImageEncoder(nn.Module):
    """
    ResNet-based Image Encoder for CLIP.
    
    Converts images into fixed-size embedding vectors that can be
    compared with text embeddings using dot product similarity.
    
    Architecture:
        Input: (batch, 3, 224, 224) - RGB image
        
        Stem:
            Conv 7x7, stride 2 → (batch, 64, 112, 112)
            MaxPool 3x3, stride 2 → (batch, 64, 56, 56)
        
        Layer 1: 2x ResidualBlock → (batch, 64, 56, 56)
        Layer 2: 2x ResidualBlock → (batch, 128, 28, 28)
        Layer 3: 2x ResidualBlock → (batch, 256, 14, 14)
        Layer 4: 2x ResidualBlock → (batch, 512, 7, 7)
        
        Global Average Pool → (batch, 512)
        Projection → (batch, embed_dim)
        
    Args:
        embed_dim: Output embedding dimension (default 512)
        layers: Number of blocks per layer (default [2,2,2,2] for ResNet-18)
    """
    
    def __init__(self, embed_dim: int = 512, layers: tuple = (2, 2, 2, 2)):
        super().__init__()
        
        self.embed_dim = embed_dim
        
        # ==================== STEM ====================
        # Initial convolution: large kernel to capture low-level features
        # Stride 2 reduces 224 → 112
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)  # 112 → 56
        )
        
        # ==================== RESIDUAL LAYERS ====================
        # Each layer doubles channels and halves spatial dimensions (except layer1)
        self.layer1 = self._make_layer(64, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(64, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(128, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(256, 512, layers[3], stride=2)
        
        # ==================== HEAD ====================
        # Global Average Pooling: (batch, 512, 7, 7) → (batch, 512, 1, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Projection to embedding space
        self.projection = nn.Linear(512, embed_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _make_layer(self, in_channels: int, out_channels: int, 
                    num_blocks: int, stride: int) -> nn.Sequential:
        """
        Create a layer of residual blocks.
        
        Args:
            in_channels: Input channels
            out_channels: Output channels
            num_blocks: Number of residual blocks
            stride: Stride for first block (others use stride=1)
        """
        layers = []
        
        # First block may change dimensions
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        
        # Remaining blocks maintain dimensions
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode images into embedding vectors.
        
        Args:
            x: Batch of images, shape (batch, 3, 224, 224)
            
        Returns:
            Image embeddings, shape (batch, embed_dim)
        """
        # Stem
        x = self.stem(x)        # (batch, 64, 56, 56)
        
        # Residual layers
        x = self.layer1(x)      # (batch, 64, 56, 56)
        x = self.layer2(x)      # (batch, 128, 28, 28)
        x = self.layer3(x)      # (batch, 256, 14, 14)
        x = self.layer4(x)      # (batch, 512, 7, 7)
        
        # Global pooling
        x = self.avgpool(x)     # (batch, 512, 1, 1)
        x = x.flatten(1)        # (batch, 512)
        
        # Project to embedding space
        x = self.projection(x)  # (batch, embed_dim)
        
        return x


# ==================== TESTING ====================
if __name__ == "__main__":
    # Test the image encoder
    print("Testing ImageEncoder...")
    
    encoder = ImageEncoder(embed_dim=256)
    
    # Create dummy batch of 4 images
    dummy_images = torch.randn(4, 3, 224, 224)
    
    # Forward pass
    embeddings = encoder(dummy_images)
    
    print(f"✅ Input shape:  {dummy_images.shape}")
    print(f"✅ Output shape: {embeddings.shape}")
    print(f"✅ Parameters:   {sum(p.numel() for p in encoder.parameters()):,}")
