"""
Text Encoder for CLIP.

This module implements a Transformer-based text encoder that converts
tokenized text into fixed-size embedding vectors.

Architecture:
    Token IDs (batch, seq_len) → Transformer → Vector (batch, embed_dim)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention mechanism.
    
    The attention mechanism allows each word to "look at" other words
    in the sentence and decide how much to focus on each one.
    
    Math:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
        
        Where:
        - Q (Query): "What am I looking for?"
        - K (Key): "What information do I have?"
        - V (Value): "What do I return?"
        - sqrt(d_k): Scaling factor to prevent large dot products
    
    Multi-Head: Run attention multiple times in parallel with different
    learned projections. Each "head" can learn different relationships:
    - Head 1 might learn subject-verb relationships
    - Head 2 might learn adjective-noun relationships
    - etc.
    
    Args:
        embed_dim: Total embedding dimension
        num_heads: Number of attention heads
        dropout: Dropout probability
    """
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        
        assert embed_dim % num_heads == 0, \
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5  # 1 / sqrt(d_k)
        
        # Combined projection for Q, K, V (more efficient than 3 separate)
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Apply multi-head self-attention.
        
        Args:
            x: Input tensor, shape (batch, seq_len, embed_dim)
            mask: Optional attention mask, shape (batch, 1, seq_len, seq_len)
                  0 = attend, -inf = ignore
        
        Returns:
            Output tensor, shape (batch, seq_len, embed_dim)
        """
        B, S, D = x.shape  # Batch, Sequence length, Dimension
        
        # Step 1: Project to Q, K, V
        # (B, S, D) → (B, S, 3*D) → (B, S, 3, num_heads, head_dim)
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(B, S, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, S, head_dim)
        Q, K, V = qkv[0], qkv[1], qkv[2]  # Each: (B, num_heads, S, head_dim)
        
        # Step 2: Compute attention scores
        # (B, heads, S, head_dim) @ (B, heads, head_dim, S) → (B, heads, S, S)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        # Step 3: Apply mask if provided (for causal attention)
        if mask is not None:
            attn_scores = attn_scores + mask  # mask has -inf for positions to ignore
        
        # Step 4: Softmax to get attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Step 5: Apply attention to values
        # (B, heads, S, S) @ (B, heads, S, head_dim) → (B, heads, S, head_dim)
        out = torch.matmul(attn_weights, V)
        
        # Step 6: Concatenate heads and project
        out = out.transpose(1, 2).reshape(B, S, D)  # (B, S, D)
        out = self.out_proj(out)
        
        return out


class MLP(nn.Module):
    """
    Feed-Forward Network (MLP) for Transformer.
    
    A simple two-layer MLP that processes each position independently.
    
    Architecture:
        Linear(D → 4D) → GELU → Dropout → Linear(4D → D) → Dropout
    
    Why expand then contract?
    - The expansion (D → 4D) creates a larger space for computation
    - The model can learn complex transformations in this space
    - Then compress back to original dimension
    
    Args:
        embed_dim: Input/output dimension
        mlp_ratio: Hidden dimension multiplier (default 4.0)
        dropout: Dropout probability
    """
    
    def __init__(self, embed_dim: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        
        hidden_dim = int(embed_dim * mlp_ratio)
        
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.gelu = nn.GELU()  # Smoother than ReLU, used in modern transformers
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor, shape (batch, seq_len, embed_dim)
        Returns:
            Output tensor, shape (batch, seq_len, embed_dim)
        """
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """
    A single Transformer block.
    
    Architecture (Pre-LayerNorm, used by GPT-2/3 and CLIP):
    
        x ──┬── LayerNorm → Attention ──┬── (+) ──┬── LayerNorm → MLP ──┬── (+) → output
            │                           │         │                     │
            └───────────────────────────┘         └─────────────────────┘
                  (residual)                           (residual)
    
    Why Pre-LayerNorm?
    - More stable training than Post-LayerNorm (original Transformer)
    - Gradients flow better through residual connections
    - Used in all modern large language models
    
    Args:
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        mlp_ratio: MLP expansion ratio
        dropout: Dropout probability
    """
    
    def __init__(self, embed_dim: int, num_heads: int, 
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor, shape (batch, seq_len, embed_dim)
            mask: Optional attention mask
        Returns:
            Output tensor, shape (batch, seq_len, embed_dim)
        """
        # Attention block with residual
        x = x + self.attn(self.ln1(x), mask)
        
        # MLP block with residual
        x = x + self.mlp(self.ln2(x))
        
        return x


class TextEncoder(nn.Module):
    """
    Transformer-based Text Encoder for CLIP.
    
    Converts tokenized text into fixed-size embedding vectors that can be
    compared with image embeddings using dot product similarity.
    
    Architecture:
        Token IDs (batch, seq_len)
            ↓
        Token Embedding: ID → vector
            ↓
        + Positional Embedding: position → vector
            ↓
        N × Transformer Blocks (attention + MLP)
            ↓
        Layer Norm
            ↓
        Take last token embedding (represents whole sequence)
            ↓
        Output: (batch, embed_dim)
    
    Args:
        vocab_size: Size of vocabulary (number of unique tokens)
        embed_dim: Embedding dimension
        num_heads: Number of attention heads per block
        num_layers: Number of transformer blocks
        max_seq_len: Maximum sequence length
        mlp_ratio: MLP hidden dimension multiplier
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        vocab_size: int = 49408,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        max_seq_len: int = 77,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        
        # ==================== EMBEDDINGS ====================
        # Token embedding: convert token ID to vector
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Positional embedding: learnable position vectors
        # Unlike sinusoidal (original Transformer), CLIP learns positions
        self.positional_embedding = nn.Parameter(
            torch.randn(max_seq_len, embed_dim) * 0.01
        )
        
        # ==================== TRANSFORMER ====================
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])
        
        # Final layer normalization
        self.ln_final = nn.LayerNorm(embed_dim)
        
        # ==================== PROJECTION ====================
        # Optional projection matrix (can help with training)
        self.projection = nn.Parameter(torch.randn(embed_dim, embed_dim) * 0.01)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        
        for block in self.blocks:
            # Initialize attention output and MLP output projections
            nn.init.normal_(block.attn.out_proj.weight, std=0.02)
            nn.init.normal_(block.mlp.fc2.weight, std=0.02)
    
    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create a causal attention mask.
        
        In causal (autoregressive) attention, each position can only
        attend to previous positions. This is represented by a triangular mask.
        
        Example for seq_len=4:
            [[0, -inf, -inf, -inf],
             [0,    0, -inf, -inf],
             [0,    0,    0, -inf],
             [0,    0,    0,    0]]
        
        Position 0 sees only position 0
        Position 1 sees positions 0, 1
        Position 2 sees positions 0, 1, 2
        etc.
        """
        # Create triangular mask
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device) * float('-inf'),
            diagonal=1
        )
        return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Encode text tokens into embedding vectors.
        
        Args:
            input_ids: Token IDs, shape (batch, seq_len)
            
        Returns:
            Text embeddings, shape (batch, embed_dim)
        """
        B, S = input_ids.shape
        device = input_ids.device
        
        # Step 1: Token embeddings
        x = self.token_embedding(input_ids)  # (B, S, D)
        
        # Step 2: Add positional embeddings
        x = x + self.positional_embedding[:S]
        
        # Step 3: Create causal mask
        mask = self._create_causal_mask(S, device)
        
        # Step 4: Apply transformer blocks
        for block in self.blocks:
            x = block(x, mask)
        
        # Step 5: Final layer norm
        x = self.ln_final(x)
        
        # Step 6: Take the last token as the sequence representation
        # (Similar to [CLS] in BERT, but at the end)
        # This works because with causal masking, the last token
        # has "seen" all previous tokens through attention
        x = x[:, -1, :]  # (B, D)
        
        # Step 7: Apply projection
        x = x @ self.projection
        
        return x


# ==================== TESTING ====================
if __name__ == "__main__":
    print("Testing TextEncoder...")
    
    encoder = TextEncoder(
        vocab_size=1000,
        embed_dim=256,
        num_heads=4,
        num_layers=4
    )
    
    # Create dummy batch of 4 sequences, length 20
    dummy_tokens = torch.randint(0, 1000, (4, 20))
    
    # Forward pass
    embeddings = encoder(dummy_tokens)
    
    print(f"✅ Input shape:  {dummy_tokens.shape}")
    print(f"✅ Output shape: {embeddings.shape}")
    print(f"✅ Parameters:   {sum(p.numel() for p in encoder.parameters()):,}")
