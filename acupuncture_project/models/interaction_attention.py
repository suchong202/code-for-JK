# -*- coding: utf-8 -*-
"""
Interaction Attention Module (runnable)
======================================

This file implements the "interaction attention module" that performs
bidirectional interaction attention between visual features (from feature_extractor.VisionEncoder)
and text features (using the built-in ConceptEncoder), and outputs
node features that can be directly fed into a Graph Neural Network (GNN)
as well as optional dense edge affinity logits.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ===== Import your previous vision module =====
from feature_extractor import VisionEncoder


# ----------------------------
# Text side: a runnable lightweight ConceptEncoder
# ----------------------------
class ConceptEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int = 30522,
        d_model: int = 768,
        n_heads: int = 8,
        n_layers: int = 2,
        d_ff: int = 2048,
        max_len: int = 256,
        dropout: float = 0.1,
        embed_in_place: bool = False,
        in_dim: Optional[int] = None
    ):
        super().__init__()
        self.embed_in_place = embed_in_place
        if not embed_in_place:
            self.token_embed = nn.Embedding(vocab_size, d_model)
        else:
            assert in_dim is not None, "in_dim must be provided when embed_in_place=True"
            self.in_proj = nn.Linear(in_dim, d_model)

        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.embed_in_place:
            x = self.in_proj(tokens)
        else:
            x = self.token_embed(tokens)

        B, N, D = x.shape
        pos = self.pos_embed[:, :N, :].to(x.dtype).to(x.device)
        x = x + pos
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)  # [B, N, D]
        return self.norm(x)


# ----------------------------
# Basic building blocks for interaction attention
# ----------------------------
class LayerNormFp32(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        orig_dtype = x.dtype
        return super().forward(x.to(torch.float32)).to(orig_dtype)


def _make_attention_mask(key_padding_mask: Optional[torch.Tensor], q_len: int) -> Optional[torch.Tensor]:
    """
    Convert key padding mask (True=valid) into additive mask (masked=-inf)
    Returns shape (B, 1, Q, K)
    """
    if key_padding_mask is None:
        return None
    k_valid = key_padding_mask.bool()
    k_invalid = ~k_valid  # True indicates positions to mask
    B, K = k_invalid.shape
    base = torch.zeros(B, 1, 1, K, dtype=torch.float32, device=k_invalid.device)
    base = base.masked_fill(k_invalid.view(B, 1, 1, K), float("-inf"))
    if q_len != 1:
        base = base.expand(-1, 1, q_len, -1)  # (B, 1, Q, K)
    return base


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, bias: bool = True):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, Q, _ = q.shape
        q = self.q_proj(q).contiguous()
        k = self.k_proj(k).contiguous()
        v = self.v_proj(v).contiguous()

        def split(x):
            return x.view(B, -1, self.n_heads, self.d_head).transpose(1, 2).contiguous()  # (B, H, L, Dh)

        q, k, v = map(split, (q, k, v))
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)  # (B, H, Q, K)
        if attn_mask is not None:
            scores = scores + attn_mask
        attn = scores.softmax(dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)  # (B, H, Q, Dh)
        context = context.transpose(1, 2).contiguous().view(B, Q, self.d_model)
        return self.out_proj(context)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CoAttentionBlock(nn.Module):
    """Bidirectional co-attention (V->T / T->V) + residual + feed-forward"""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.atn_v2t = MultiHeadAttention(d_model, n_heads, dropout)
        self.atn_t2v = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln_v1 = LayerNormFp32(d_model)
        self.ln_t1 = LayerNormFp32(d_model)
        self.ln_v2 = LayerNormFp32(d_model)
        self.ln_t2 = LayerNormFp32(d_model)
        self.ffn_v = FeedForward(d_model, d_ff, dropout)
        self.ffn_t = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        v: torch.Tensor,
        t: torch.Tensor,
        v_mask: Optional[torch.Tensor] = None,
        t_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Note: mask here means True=valid; we invert when converting
        mask_v = _make_attention_mask(v_mask, q_len=t.size(1))  # t->v (Q=t, K=v)
        mask_t = _make_attention_mask(t_mask, q_len=v.size(1))  # v->t (Q=v, K=t)

        v_res, t_res = v, t
        v = self.ln_v1(v)
        t = self.ln_t1(t)

        # V queries attend to T  -> output length = len(v)
        v_ctx = self.atn_v2t(v, t, t, attn_mask=mask_t)
        v = v_res + self.drop(v_ctx)

        # T queries attend to V  -> output length = len(t)
        t_ctx = self.atn_t2v(t, v_res, v_res, attn_mask=mask_v)
        t = t_res + self.drop(t_ctx)

        # FFN
        v = v + self.ffn_v(self.ln_v2(v))
        t = t + self.ffn_t(self.ln_t2(t))
        return v, t


class CrossModalGatedFusion(nn.Module):
    """Gated fusion: produce fused sequence representations for both modalities"""
    def __init__(self, d_model: int):
        super().__init__()
        self.gate_v = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.Sigmoid())
        self.gate_t = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.Sigmoid())
        self.fuse_v = nn.Linear(d_model * 2, d_model)
        self.fuse_t = nn.Linear(d_model * 2, d_model)

    def forward(self, v: torch.Tensor, t: torch.Tensor, v_to_t: torch.Tensor, t_to_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Shape assertions: must align with respective queries
        assert v.shape[:2] == v_to_t.shape[:2], f"v_to_t must align with v: {v.shape} vs {v_to_t.shape}"
        assert t.shape[:2] == t_to_v.shape[:2], f"t_to_v must align with t: {t.shape} vs {t_to_v.shape}"

        v_cat = torch.cat([v, v_to_t], dim=-1)
        t_cat = torch.cat([t, t_to_v], dim=-1)
        gv = self.gate_v(v_cat)
        gt = self.gate_t(t_cat)
        v_fused = self.fuse_v(torch.cat([v, gv * v_to_t + (1 - gv) * v], dim=-1))
        t_fused = self.fuse_t(torch.cat([t, gt * t_to_v + (1 - gt) * t], dim=-1))
        return v_fused, t_fused


class GlobalToken(nn.Module):
    """Optional learnable global token (like CLS)"""
    def __init__(self, d_model: int):
        super().__init__()
        self.token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = x.size(0)
        cls = self.token.expand(B, 1, -1)
        if mask is None:
            return torch.cat([cls, x], dim=1), None
        cls_mask = torch.ones(B, 1, dtype=mask.dtype, device=mask.device)  # True=valid
        return torch.cat([cls, x], dim=1), torch.cat([cls_mask, mask], dim=1)


# ----------------------------
# Main interaction module
# ----------------------------
@dataclass
class InteractionAttentionConfig:
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    num_layers: int = 2
    dropout: float = 0.1
    use_global_tokens: bool = True
    make_edge_logits: bool = True
    edge_symmetric: bool = True


class InteractionAttention(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ff: int = 2048, num_layers: int = 2,
                 dropout: float = 0.1, use_global_tokens: bool = True, make_edge_logits: bool = True,
                 edge_symmetric: bool = True, v_in: Optional[int] = None, t_in: Optional[int] = None):
        super().__init__()
        self.cfg = InteractionAttentionConfig(
            d_model=d_model, n_heads=n_heads, d_ff=d_ff, num_layers=num_layers, dropout=dropout,
            use_global_tokens=use_global_tokens, make_edge_logits=make_edge_logits, edge_symmetric=edge_symmetric
        )
        self.proj_v = nn.Identity() if (v_in is None or v_in == d_model) else nn.Linear(v_in, d_model)
        self.proj_t = nn.Identity() if (t_in is None or t_in == d_model) else nn.Linear(t_in, d_model)

        self.global_v = GlobalToken(d_model) if use_global_tokens else None
        self.global_t = GlobalToken(d_model) if use_global_tokens else None

        self.layers = nn.ModuleList([CoAttentionBlock(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)])
        self.fusion = CrossModalGatedFusion(d_model)

        if make_edge_logits:
            self.edge_left = nn.Linear(d_model, d_model, bias=False)
            self.edge_right = nn.Linear(d_model, d_model, bias=False)
            if edge_symmetric:
                self.edge_right.weight = self.edge_left.weight  # share parameters to enforce symmetry

        self.pool = nn.Linear(d_model, d_model)
        self.norm = LayerNormFp32(d_model)

    def _project(self, v: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(self.proj_v, nn.Linear):
            v = self.proj_v(v)
        if isinstance(self.proj_t, nn.Linear):
            t = self.proj_t(t)
        return v, t

    def forward(
        self,
        visual: torch.Tensor,  # [B, N_v, D_v]
        text: torch.Tensor,    # [B, N_t, D_t]
        v_mask: Optional[torch.Tensor] = None,  # [B, N_v] True=valid
        t_mask: Optional[torch.Tensor] = None,  # [B, N_t] True=valid
    ) -> Dict[str, torch.Tensor]:
        v, t = self._project(visual, text)

        if self.global_v is not None:
            v, v_mask = self.global_v(v, v_mask)
        if self.global_t is not None:
            t, t_mask = self.global_t(t, t_mask)

        for layer in self.layers:
            v_new, t_new = layer(v, t, v_mask=v_mask, t_mask=t_mask)
            # Key fix: v_to_t should align with v (length = len(v)), t_to_v with t
            v, t = self.fusion(v, t, v_to_t=v_new, t_to_v=t_new)

        v_nodes = self.norm(v)
        t_nodes = self.norm(t)
        fused_nodes = torch.cat([v_nodes, t_nodes], dim=1)

        if self.cfg.use_global_tokens:
            graph_repr = self.pool(0.5 * (v_nodes[:, 0] + t_nodes[:, 0]))
        else:
            graph_repr = self.pool(fused_nodes.mean(dim=1))

        outputs: Dict[str, torch.Tensor] = {
            "v_nodes": v_nodes,
            "t_nodes": t_nodes,
            "fused_nodes": fused_nodes,
            "graph_repr": graph_repr,
        }

        if self.cfg.make_edge_logits:
            left = self.edge_left(fused_nodes)
            right = self.edge_right(fused_nodes)
            edge_logits = torch.matmul(left, right.transpose(-2, -1)) / (left.size(-1) ** 0.5)
            outputs["edge_logits"] = edge_logits

        return outputs


# ----------------------------
# Vision adapter
# ----------------------------
class VisionBackboneAdapter(nn.Module):
    def __init__(self, vision_encoder: VisionEncoder):
        super().__init__()
        self.ve = vision_encoder

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.ve(images)  # {"logits","global_vision","joint_vision"}
        nodes = out["joint_vision"]  # [B, N_v, D_v]
        B, N, _ = nodes.shape
        mask = torch.ones(B, N, dtype=torch.bool, device=nodes.device)
        return nodes, mask


# ----------------------------
# Self test
# ----------------------------
def _self_test_run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vision_model = VisionEncoder(num_classes=4, n_joints=9, joint_dim=256).to(device)
    vision_adapter = VisionBackboneAdapter(vision_model)

    text_model = ConceptEncoder(
        vocab_size=30522, d_model=768, n_heads=8, n_layers=2, d_ff=2048, max_len=64,
        dropout=0.1, embed_in_place=False
    ).to(device)

    xattn = InteractionAttention(
        d_model=512, n_heads=8, d_ff=2048, num_layers=2, dropout=0.1,
        use_global_tokens=True, make_edge_logits=True, edge_symmetric=True,
        v_in=256, t_in=768
    ).to(device)

    B = 2
    images = torch.randn(B, 5, 3, 224, 224, device=device)
    text_len = 32
    tokens = torch.randint(low=0, high=30522, size=(B, text_len), device=device)
    t_pad_mask = torch.zeros(B, text_len, dtype=torch.bool, device=device)  # all valid (False = padding)

    with torch.no_grad():
        v_nodes, v_mask = vision_adapter(images)                      # [B, N_v, 256], [B, N_v]
        t_nodes = text_model(tokens, key_padding_mask=t_pad_mask)     # [B, N_t, 768]
        t_mask = ~t_pad_mask                                          # True=valid

        out = xattn(v_nodes, t_nodes, v_mask=v_mask, t_mask=t_mask)

    for k, v in out.items():
        print(f"{k:12s}", tuple(v.shape))


if __name__ == "__main__":
    _self_test_run()