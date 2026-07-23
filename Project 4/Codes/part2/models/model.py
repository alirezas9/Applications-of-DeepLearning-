"""
A from-scratch implementation of the Vision Transformer (ViT), as in
"An Image is Worth 16x16 Words" (Dosovitskiy et al., 2020), built only from
basic PyTorch building blocks (nn.Linear, nn.LayerNorm, nn.GELU, nn.Conv2d, ...).

No ready-made attention/transformer modules (nn.MultiheadAttention,
nn.TransformerEncoder, timm, etc.) are used. Multi-head self-attention and
the encoder block are written out explicitly so that:
  (a) we actually implement the mechanism ourselves, and
  (b) the intermediate Q-K attention matrices are directly accessible,
      which is needed for the attention-map visualizations in section 2-b.
"""

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """
    Splits the image into non-overlapping PxP patches and linearly projects
    each flattened patch to `embed_dim`.

    Implemented as a single Conv2d(kernel_size=stride=patch_size): this is
    mathematically identical to flattening each patch and multiplying it by
    a shared weight matrix (the conv kernel IS that linear projection), just
    without an explicit unfold/reshape step.
    """

    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=128):
        super().__init__()
        assert img_size % patch_size == 0, "image size must be divisible by patch size"
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)            # (B, embed_dim, grid, grid)
        x = x.flatten(2)            # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)       # (B, num_patches, embed_dim)
        return x


class MultiHeadSelfAttention(nn.Module):
    """
    Scaled dot-product multi-head self-attention, written out explicitly
    (no nn.MultiheadAttention) so that the per-head Q-K attention matrix can
    be returned for visualization.
    """

    def __init__(self, embed_dim, num_heads, attn_dropout=0.0, proj_dropout=0.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, x, return_attention=False):
        B, N, D = x.shape

        qkv = self.qkv(x)                                     # (B, N, 3D)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)                       # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_scores = (q @ k.transpose(-2, -1)) * self.scale   # (B, heads, N, N)
        attn = attn_scores.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = attn @ v                                         # (B, heads, N, head_dim)
        out = out.transpose(1, 2).reshape(B, N, D)              # (B, N, D)
        out = self.proj(out)
        out = self.proj_drop(out)

        if return_attention:
            return out, attn       # attn: (B, heads, N, N)
        return out, None


class MLP(nn.Module):
    """Position-wise feed-forward network used inside each encoder block."""

    def __init__(self, embed_dim, mlp_dim, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, mlp_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerEncoderBlock(nn.Module):
    """Pre-LN transformer block: LN -> MHSA -> residual, LN -> MLP -> residual."""

    def __init__(self, embed_dim, num_heads, mlp_dim, dropout=0.0, attn_dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, attn_dropout, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, dropout)

    def forward(self, x, return_attention=False):
        attn_out, attn_weights = self.attn(self.norm1(x), return_attention=return_attention)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class ViT(nn.Module):
    """
    Vision Transformer for image classification.

    image -> patch embedding -> prepend [CLS] -> + position embedding
          -> N x TransformerEncoderBlock -> LayerNorm -> CLS token -> linear head
    """

    def __init__(
        self,
        img_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        embed_dim=128,
        num_layers=4,
        num_heads=8,
        mlp_dim=128,
        dropout=0.1,
        attn_dropout=0.0,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.grid_size = self.patch_embed.grid_size

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_dim, dropout, attn_dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, return_attention=False):
        """
        Parameters
        ----------
        x : Tensor (B, C, H, W)
        return_attention : bool
            If True, also returns a list (length = num_layers) of attention
            matrices of shape (B, num_heads, N, N), N = num_patches + 1.

        Returns
        -------
        logits : Tensor (B, num_classes)
        attentions : list[Tensor] or None
        """
        B = x.shape[0]
        x = self.patch_embed(x)                            # (B, num_patches, D)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)               # (B, 1+num_patches, D)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        attentions = [] if return_attention else None
        for block in self.blocks:
            x, attn = block(x, return_attention=return_attention)
            if return_attention:
                attentions.append(attn)

        x = self.norm(x)
        cls_out = x[:, 0]                                   # (B, D) -- the CLS token
        logits = self.head(cls_out)
        return logits, attentions


def build_model(cfg):
    """Builds a ViT model from a config dict (see config/config.yaml)."""
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    return ViT(
        img_size=data_cfg.get("image_size", 32),
        patch_size=model_cfg.get("patch_size", 4),
        in_channels=model_cfg.get("in_channels", 3),
        num_classes=data_cfg.get("num_classes", 10),
        embed_dim=model_cfg.get("embed_dim", 128),
        num_layers=model_cfg.get("num_layers", 4),
        num_heads=model_cfg.get("num_heads", 8),
        mlp_dim=model_cfg.get("mlp_dim", 128),
        dropout=model_cfg.get("dropout", 0.1),
        attn_dropout=model_cfg.get("attn_dropout", 0.0),
    )


if __name__ == "__main__":
    # Quick shape check: `python models/model.py`
    model = ViT(img_size=32, patch_size=4, embed_dim=128, num_layers=4, num_heads=8, mlp_dim=128)
    dummy = torch.randn(2, 3, 32, 32)
    logits, attentions = model(dummy, return_attention=True)
    print("logits:", logits.shape)
    print("num attention maps:", len(attentions))
    print("attention map shape (layer 0):", attentions[0].shape)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {n_params:,}")
