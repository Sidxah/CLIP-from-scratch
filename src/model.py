"""
CLIP Model - Contrastive Language-Image Pre-training.

This module combines the image encoder and text encoder into
a complete CLIP model with contrastive loss.

The key idea: learn to place matching image-text pairs close together
in a shared embedding space, while pushing non-matching pairs apart.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .image_encoder import ImageEncoder
from .text_encoder import TextEncoder


class CLIP(nn.Module):
    """
    Complete CLIP Model.
    
    CLIP learns a shared embedding space where:
    - Matching image-text pairs have HIGH similarity (close to 1)
    - Non-matching pairs have LOW similarity (close to 0)
    
    This is achieved through contrastive learning:
    - In a batch of N pairs, there are N correct matches (diagonal)
    - And N² - N incorrect matches (off-diagonal)
    - The model learns to maximize diagonal, minimize off-diagonal
    
    Architecture:
        Image → ImageEncoder → normalize → image_embedding
        Text  → TextEncoder  → normalize → text_embedding
        
        similarity = image_embedding @ text_embedding.T / temperature
        loss = cross_entropy(similarity, labels)
    
    Args:
        embed_dim: Dimension of shared embedding space
        image_encoder_layers: ResNet layer configuration
        vocab_size: Text vocabulary size
        text_num_heads: Number of attention heads
        text_num_layers: Number of transformer blocks
        max_seq_len: Maximum text sequence length
        temperature: Initial temperature for softmax
        learnable_temperature: Whether to learn temperature
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        image_encoder_layers: tuple = (2, 2, 2, 2),
        vocab_size: int = 49408,
        text_num_heads: int = 8,
        text_num_layers: int = 6,
        max_seq_len: int = 77,
        temperature: float = 0.07,
        learnable_temperature: bool = True
    ):
        super().__init__()
        
        # ==================== ENCODERS ====================
        self.image_encoder = ImageEncoder(
            embed_dim=embed_dim,
            layers=image_encoder_layers
        )
        
        self.text_encoder = TextEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=text_num_heads,
            num_layers=text_num_layers,
            max_seq_len=max_seq_len
        )
        
        # ==================== TEMPERATURE ====================
        # Temperature controls the "sharpness" of the softmax:
        # - Low temperature (0.07): sharp, confident predictions
        # - High temperature (1.0): soft, uncertain predictions
        #
        # We store log(1/temperature) for numerical stability
        # Then temperature = exp(-logit_scale) = 1/exp(logit_scale)
        if learnable_temperature:
            # Initialize to log(1/0.07) ≈ 2.66
            self.logit_scale = nn.Parameter(
                torch.tensor(1.0 / temperature).log()
            )
        else:
            self.register_buffer(
                'logit_scale',
                torch.tensor(1.0 / temperature).log()
            )
    
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode images to normalized embeddings.
        
        Args:
            images: (batch, 3, 224, 224)
        Returns:
            Normalized embeddings: (batch, embed_dim)
        """
        embeddings = self.image_encoder(images)
        embeddings = F.normalize(embeddings, dim=-1)
        return embeddings
    
    def encode_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Encode text to normalized embeddings.
        
        Args:
            input_ids: (batch, seq_len)
        Returns:
            Normalized embeddings: (batch, embed_dim)
        """
        embeddings = self.text_encoder(input_ids)
        embeddings = F.normalize(embeddings, dim=-1)
        return embeddings
    
    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: compute embeddings and contrastive loss.
        
        Args:
            images: (batch, 3, 224, 224) - batch of images
            input_ids: (batch, seq_len) - batch of tokenized texts
            
        Returns:
            loss: Scalar contrastive loss
            logits: (batch, batch) similarity matrix
        """
        # Step 1: Encode both modalities
        image_embeddings = self.encode_image(images)
        text_embeddings = self.encode_text(input_ids)
        
        # Step 2: Compute temperature
        # Clamp to prevent numerical issues
        logit_scale = self.logit_scale.exp().clamp(max=100.0)
        
        # Step 3: Compute similarity matrix
        # (batch, embed_dim) @ (embed_dim, batch) → (batch, batch)
        # Each element [i,j] = similarity between image i and text j
        logits = logit_scale * (image_embeddings @ text_embeddings.T)
        
        # Step 4: Compute contrastive loss
        loss = self.contrastive_loss(logits)
        
        return loss, logits
    
    def contrastive_loss(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Compute symmetric contrastive loss.
        
        The loss has two parts:
        1. Image→Text: For each image, predict correct text
        2. Text→Image: For each text, predict correct image
        
        Labels are [0, 1, 2, ...] because image i matches text i.
        
        Args:
            logits: (batch, batch) similarity matrix
            
        Returns:
            loss: Scalar loss value
        """
        batch_size = logits.shape[0]
        
        # Labels: diagonal is correct (image i matches text i)
        labels = torch.arange(batch_size, device=logits.device)
        
        # Image → Text loss
        loss_i2t = F.cross_entropy(logits, labels)
        
        # Text → Image loss (transpose the matrix)
        loss_t2i = F.cross_entropy(logits.T, labels)
        
        # Average both directions
        loss = (loss_i2t + loss_t2i) / 2
        
        return loss
    
    def get_similarity(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Get similarity scores between images and texts.
        
        Useful for inference (zero-shot classification).
        
        Args:
            images: (batch_img, 3, 224, 224)
            input_ids: (batch_txt, seq_len)
            
        Returns:
            similarities: (batch_img, batch_txt)
        """
        with torch.no_grad():
            image_embeddings = self.encode_image(images)
            text_embeddings = self.encode_text(input_ids)
            
            # Cosine similarity (embeddings are already normalized)
            similarities = image_embeddings @ text_embeddings.T
            
        return similarities


def count_parameters(model: nn.Module) -> dict:
    """Count trainable parameters in model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    image_params = sum(p.numel() for p in model.image_encoder.parameters())
    text_params = sum(p.numel() for p in model.text_encoder.parameters())
    
    return {
        'total': total,
        'trainable': trainable,
        'image_encoder': image_params,
        'text_encoder': text_params
    }


# ==================== TESTING ====================
if __name__ == "__main__":
    print("Testing CLIP Model...")
    print("=" * 50)
    
    # Create model
    model = CLIP(
        embed_dim=256,
        text_num_heads=4,
        text_num_layers=4
    )
    
    # Count parameters
    params = count_parameters(model)
    print(f"📊 Parameters:")
    print(f"   Total:         {params['total']:,}")
    print(f"   Image Encoder: {params['image_encoder']:,}")
    print(f"   Text Encoder:  {params['text_encoder']:,}")
    print()
    
    # Create dummy data
    batch_size = 8
    images = torch.randn(batch_size, 3, 224, 224)
    tokens = torch.randint(0, 1000, (batch_size, 20))
    
    # Forward pass
    loss, logits = model(images, tokens)
    
    print(f"📊 Forward Pass:")
    print(f"   Image shape:  {images.shape}")
    print(f"   Token shape:  {tokens.shape}")
    print(f"   Logits shape: {logits.shape}")
    print(f"   Loss:         {loss.item():.4f}")
    print()
    
    # Expected initial loss ≈ ln(batch_size)
    expected_loss = torch.tensor(batch_size).float().log()
    print(f"📊 Loss Analysis:")
    print(f"   Initial loss: {loss.item():.4f}")
    print(f"   Expected:     {expected_loss.item():.4f} (ln({batch_size}))")
    print(f"   ✅ Loss is reasonable!" if abs(loss.item() - expected_loss.item()) < 1.0 else "   ⚠️ Loss seems off")
