import math
from typing import List, Dict, Optional, Literal, Tuple

import pandas as pd
import torch
import torch.nn as nn

try:
    from transformers import AutoTokenizer, AutoModel
except Exception:
    AutoTokenizer = None
    AutoModel = None


# -----------------------------
# Joint-aware text projection (from token sequence to n_joints text vectors)
# -----------------------------
class JointTextProjector(nn.Module):
    """
    Token sequence -> n_joints joint-aware text vectors (cross-attention)
    Supports key_padding_mask to prevent PAD from affecting attention.
    """
    def __init__(
        self,
        d_in: int,
        d_out: int = 256,
        n_joints: int = 9,
        n_heads: int = 4,
        dropout: float = 0.1,
        proj_norm: bool = True,
    ):
        super().__init__()
        self.n_joints = n_joints

        # Learnable joint query vectors [n_joints, d_in]
        self.q = nn.Parameter(torch.empty(n_joints, d_in))
        nn.init.xavier_uniform_(self.q)

        self.attn = nn.MultiheadAttention(
            embed_dim=d_in,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        layers = [nn.Linear(d_in, d_out), nn.GELU()]
        if proj_norm:
            layers.append(nn.LayerNorm(d_out))
        layers.append(nn.Dropout(dropout))
        self.proj = nn.Sequential(*layers)

    def forward(
        self,
        token_feats: torch.Tensor,                # [B, L, d_in]
        key_padding_mask: Optional[torch.Tensor]  # [B, L], True=mask(PAD)
    ) -> torch.Tensor:
        B, L, D = token_feats.shape
        q = self.q.unsqueeze(0).expand(B, -1, -1)  # [B, n_joints, D]
        joint_ctx, _ = self.attn(
            query=q,
            key=token_feats,
            value=token_feats,
            key_padding_mask=key_padding_mask,     # Prevent PAD from participating
            need_weights=False,
        )  # [B, n_joints, D]
        return self.proj(joint_ctx)                # [B, n_joints, d_out]


# -----------------------------
# FiLM head: generate gamma/beta from joint text
# -----------------------------
class FiLMHead(nn.Module):
    """Generate FiLM gamma/beta from joint text vectors for modulating visual features"""
    def __init__(self, d: int, dropout: float = 0.1, use_norm: bool = True):
        super().__init__()
        def block():
            return nn.Sequential(
                nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)
            )
        self.gamma = block()
        self.beta  = block()
        self.norm = nn.LayerNorm(d) if use_norm else nn.Identity()

    def forward(self, joint_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # joint_text: [B, n_joints, d]
        g = self.gamma(joint_text)
        b = self.beta(joint_text)
        # Normalization helps numerical stability
        return self.norm(g), self.norm(b)


# -----------------------------
# Concept encoder (text side)
# -----------------------------
class ConceptEncoder(nn.Module):
    """
    Concept learning module:
      Input: B text descriptions (Chinese/English)
      Output (dictionary):
        - global_text:         [B, d]                sentence-level vector (for global alignment)
        - joint_text:          [B, n_joints, d]      joint concept vectors (for local alignment / graph prompting)
        - gamma / beta:        [B, n_joints, d]      FiLM parameters (visual modulation)
        - edge_bias (optional):    [B, n_joints, n_joints] text-induced edge prior (row-normalized)
        - token_feats (optional):  [B, L, d_in] or [B, L, d] for later cross-attention usage
        - attention_mask:      [B, L]  (1/0)
        - key_padding_mask:    [B, L]  (True=PAD)
    """
    def __init__(
        self,
        pretrained_name: str = r"D:\models\bert-base-chinese",  # Local or HF name
        d_out: int = 256,                # Align with visual joint_dim
        n_joints: int = 9,
        n_heads: int = 4,
        dropout: float = 0.1,
        global_pool: Literal["cls", "mean"] = "cls",
        make_edge_bias: bool = True,
        symmetrize_edge_bias: bool = True,
        use_amp: bool = False,
        gradient_checkpointing: bool = False,
        max_length: int = 128,
        freeze_backbone: bool = False,
        normalize_global_text: bool = False,
        normalize_joint_text: bool = False,
        return_tokens: bool = True,          # Reserve for later cross-modal attention
        project_tokens: bool = False,        # If True, return projected tokens (d_out)
        proj_norm: bool = True,              # Whether to add LayerNorm in projection layer
        learnable_temperature: bool = True,  # Whether temperature for edge_bias is learnable
    ):
        super().__init__()
        if AutoTokenizer is None or AutoModel is None:
            raise ImportError("Please install transformers to use ConceptEncoder.")

        # Load tokenizer & backbone
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
        self.text_model = AutoModel.from_pretrained(pretrained_name)
        if gradient_checkpointing and hasattr(self.text_model, "gradient_checkpointing_enable"):
            self.text_model.gradient_checkpointing_enable()

        self.max_length = max_length
        self.global_pool = global_pool
        self.use_amp = use_amp
        self.return_tokens = return_tokens
        self.project_tokens = project_tokens
        self.normalize_global_text = normalize_global_text
        self.normalize_joint_text = normalize_joint_text
        self.make_edge_bias = make_edge_bias
        self.symmetrize_edge_bias = symmetrize_edge_bias

        # Freeze backbone (optional, recommended for small data / quick validation)
        if freeze_backbone:
            for p in self.text_model.parameters():
                p.requires_grad = False

        d_in = self.text_model.config.hidden_size  # e.g., 768
        self.d_in = d_in
        self.d_out = d_out

        # Joint projection (cross-attention)
        self.joint_proj = JointTextProjector(
            d_in=d_in, d_out=d_out, n_joints=n_joints, n_heads=n_heads, dropout=dropout, proj_norm=proj_norm
        )

        # Global projection
        self.global_proj = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.GELU(),
            nn.LayerNorm(d_out) if proj_norm else nn.Identity(),
            nn.Dropout(dropout),
        )

        # FiLM head
        self.film = FiLMHead(d_out, dropout=dropout, use_norm=True)

        # (Optional) Projection layer for tokens (for returning projected tokens)
        self.token_proj = (
            nn.Sequential(
                nn.Linear(d_in, d_out),
                nn.GELU(),
                nn.LayerNorm(d_out) if proj_norm else nn.Identity(),
            )
            if project_tokens else nn.Identity()
        )

        # Temperature for edge_bias
        if learnable_temperature:
            init_temp = 5.0
            raw = math.log(math.exp(init_temp) - 1.0)
            self.raw_temp = nn.Parameter(torch.tensor(raw, dtype=torch.float32))
        else:
            self.register_parameter("raw_temp", None)
        self.learnable_temperature = learnable_temperature

    @property
    def edge_temp(self) -> torch.Tensor:
        if self.raw_temp is None:
            # Use constant temperature
            return torch.tensor(5.0, device=next(self.parameters()).device)
        return torch.nn.functional.softplus(self.raw_temp)

    # --------- helpers ----------
    def _build_key_padding_mask(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        transformers attention_mask: 1=valid, 0=PAD
        MHA key_padding_mask: True=mask out (PAD), False=keep
        """
        return (attention_mask == 0)

    def _mean_pool(
        self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1)  # [B, L, 1]
        summed = (last_hidden_state * mask).sum(dim=1)     # [B, d_in]
        denom = mask.sum(dim=1).clamp(min=1)               # [B, 1]
        return summed / denom

    def _global_from_outputs(
        self, last_hidden_state: torch.Tensor, pooler_output: Optional[torch.Tensor], attention_mask: torch.Tensor
    ) -> torch.Tensor:
        if self.global_pool == "cls":
            if pooler_output is not None:
                return pooler_output
            return last_hidden_state[:, 0, :]
        else:
            return self._mean_pool(last_hidden_state, attention_mask)

    # --------- public APIs ----------
    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """
        Inference-friendly interface: input list of texts, return tensor dict (no loss computation)
        """
        self.eval()
        return self.forward(texts)

    def forward(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)

        # Enable AMP only when needed (works well on CUDA)
        autocast_kwargs = dict(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else dict(device_type="cpu", dtype=torch.bfloat16)
        with torch.autocast(**autocast_kwargs, enabled=self.use_amp):
            out = self.text_model(**enc)
            H = out.last_hidden_state                                 # [B, L, d_in]
            cls_like = self._global_from_outputs(H, getattr(out, "pooler_output", None), enc["attention_mask"])  # [B, d_in]

            key_padding_mask = self._build_key_padding_mask(enc["attention_mask"])      # [B, L], bool
            joint_text = self.joint_proj(H, key_padding_mask=key_padding_mask)          # [B, n_joints, d_out]
            global_text = self.global_proj(cls_like)                                     # [B, d_out]

            if self.normalize_joint_text:
                joint_text = joint_text / (joint_text.norm(dim=-1, keepdim=True) + 1e-6)
            if self.normalize_global_text:
                global_text = global_text / (global_text.norm(dim=-1, keepdim=True) + 1e-6)

            gamma, beta = self.film(joint_text)                                         # [B, n_joints, d_out]

            result: Dict[str, torch.Tensor] = {
                "global_text": global_text,                 # [B, d_out]
                "joint_text": joint_text,                   # [B, n_joints, d_out]
                "gamma": gamma, "beta": beta,               # [B, n_joints, d_out]
            }

            if self.make_edge_bias:
                # Unit normalize -> cosine similarity
                jt = joint_text / (joint_text.norm(dim=-1, keepdim=True) + 1e-6)     # [B, n_joints, d_out]
                sim = torch.einsum("bid,bjd->bij", jt, jt)                           # [B, n_joints, n_joints]
                if self.symmetrize_edge_bias:
                    sim = 0.5 * (sim + sim.transpose(1, 2))
                logits = sim * self.edge_temp
                edge_bias = torch.softmax(logits, dim=-1)                             # Row-normalized
                result["edge_bias"] = edge_bias                                       # [B, J, J]

            if self.return_tokens:
                tokens_out = self.token_proj(H) if self.project_tokens else H         # [B, L, d_out] or [B, L, d_in]
                result.update({
                    "token_feats": tokens_out,
                    "attention_mask": enc["attention_mask"],                          # [B, L], 1/0
                    "key_padding_mask": key_padding_mask,                             # [B, L], True=PAD
                })

            return result

    # --------- utilities ----------
    @staticmethod
    def load_texts_from_csv(csv_path: str) -> List[str]:
        """
        Read the 'text' column from a CSV file and return a list of texts
        """
        df = pd.read_csv(csv_path)
        if "text" not in df.columns:
            raise ValueError("CSV file must contain a 'text' column")
        return df["text"].dropna().astype(str).tolist()