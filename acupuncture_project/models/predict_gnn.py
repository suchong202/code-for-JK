# -*- coding: utf-8 -*-
"""
predict_gnn.py

"""

import os
from typing import List, Dict, Optional

import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Project modules
from feature_extractor import VisionEncoder
from interaction_attention import InteractionAttention, VisionBackboneAdapter
from concept_encoder import ConceptEncoder


# -------------------------
# Configuration
# -------------------------
class Cfg:
    img_size = 224
    batch_size = 4
    num_workers = 2
    device = "cuda" if torch.cuda.is_available() else "cpu"

    n_joints = 9
    v_joint_dim = 256
    d_model = 512
    num_classes = 4
    use_edge_logits = True
    edge_blend_alpha = 0.5

    # Test paths
    test_picture_root = r"D:\acupuncture_project\data\test\picture_data"
    test_text_csv = r"D:\acupuncture_project\data\test\labeled_data\text.csv"

    # Align with new training code: default to load the global best
    # checkpoint_path = r"./checkpoints/vision_best.pth"
    checkpoint_path = r"./outputs/best_model_epoch_91_to_100.pth"
    # best_model_epoch_51_to_60.pth

    result_csv = r"./outputs/test_predictions.csv"
    confusion_matrix_png = r"./outputs/confusion_matrix.png"


# -------------------------
# Prior adjacency (9 points)
# -------------------------
def make_prior_adj(n: int = 9, device: Optional[str] = None) -> torch.Tensor:
    A = torch.zeros(n, n, dtype=torch.float32, device=device)

    thumb = [(0, 1), (1, 2), (2, 3)]
    index = [(4, 5), (5, 6), (6, 7)]
    hub = [(3, 8), (7, 8)]
    cross = [(2, 6)]
    edges = thumb + index + hub + cross

    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0

    for i in range(n):
        A[i, i] = 1.0

    return A


# -------------------------
# GCN
# -------------------------
def gcn_norm(A: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if A.dim() == 2:
        deg = A.sum(-1)
        d_inv_sqrt = (deg + eps).pow(-0.5)
        return d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :]
    elif A.dim() == 3:
        deg = A.sum(-1)
        d_inv_sqrt = (deg + eps).pow(-0.5)
        return d_inv_sqrt.unsqueeze(-1) * A * d_inv_sqrt.unsqueeze(-2)
    else:
        raise ValueError(f"A must be 2D/3D, got {A.dim()}D")


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, X: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        X = self.lin(X)
        X = torch.bmm(A_hat, X)
        X = self.norm(self.act(X))
        return self.drop(X)


class GCNClassifier(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden: int,
        num_classes: int,
        n_joints: int = 9,
        use_edge_logits: bool = True,
        edge_blend_alpha: float = 0.5
    ):
        super().__init__()
        self.use_edge_logits = use_edge_logits
        self.edge_blend_alpha = edge_blend_alpha
        self.n_joints = n_joints

        self.gcn1 = GCNLayer(d_model, hidden)
        self.gcn2 = GCNLayer(hidden, hidden)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, num_classes)
        )

    def forward(
        self,
        X: torch.Tensor,
        A_prior: torch.Tensor,
        edge_logits: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, N, D = X.shape
        assert N == self.n_joints, f"expect {self.n_joints} joints, got {N}"

        if A_prior.dim() == 2:
            A = A_prior.unsqueeze(0).expand(B, N, N)
        elif A_prior.dim() == 3:
            A = A_prior
        else:
            raise ValueError("A_prior must be (N,N) or (B,N,N)")

        if self.use_edge_logits and edge_logits is not None:
            A = (1.0 - self.edge_blend_alpha) * A + self.edge_blend_alpha * torch.sigmoid(edge_logits)

        A_hat = gcn_norm(A)
        X = self.gcn1(X, A_hat)
        X = self.gcn2(X, A_hat)
        pooled = X.mean(dim=1)
        return self.head(pooled)


# -------------------------
# Test dataset
# -------------------------
class FiveFrameTestDataset(Dataset):
    IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    def __init__(self, picture_root: str, text_csv: str, img_size: int = 224):
        self.picture_root = picture_root
        self.text_map = self._load_text(text_csv)
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
        ])
        self.samples = self._scan_samples()

    def _load_text(self, csv_path: str) -> Dict[str, str]:
        if not os.path.exists(csv_path):
            return {}

        df = pd.read_csv(csv_path)
        text_map = {}
        for _, row in df.iterrows():
            sid = str(row.get("sample_id", row.get("id", ""))).strip()
            text = str(row.get("text", "")).strip() if "text" in row else ""
            text_map[sid] = text
        return text_map

    def _scan_samples(self):
        samples = []
        class_names = ["class1", "class2", "class3", "class4"]

        for cls_name in class_names:
            cls_dir = os.path.join(self.picture_root, cls_name)
            if not os.path.isdir(cls_dir):
                continue

            for sample_id in sorted(os.listdir(cls_dir)):
                sample_dir = os.path.join(cls_dir, sample_id)
                if not os.path.isdir(sample_dir):
                    continue

                img_files = [
                    os.path.join(sample_dir, f)
                    for f in sorted(os.listdir(sample_dir))
                    if f.lower().endswith(self.IMG_EXTS)
                ]
                if len(img_files) == 0:
                    continue

                text = self.text_map.get(sample_id, "")
                samples.append({
                    "sample_id": sample_id,
                    "img_files": img_files,
                    "text": text,
                    "label": class_names.index(cls_name)
                })

        return samples

    def __len__(self):
        return len(self.samples)

    def _load_frames(self, img_files: List[str]) -> torch.Tensor:
        if len(img_files) >= 5:
            idxs = torch.linspace(0, len(img_files) - 1, steps=5).long()
            selected = [img_files[i] for i in idxs]
        else:
            selected = img_files[:]
            while len(selected) < 5:
                selected.append(selected[-1])

        frames = [self.transform(Image.open(p).convert("RGB")) for p in selected]
        return torch.stack(frames, dim=0)

    def __getitem__(self, idx):
        s = self.samples[idx]
        frames = self._load_frames(s["img_files"])
        return frames, s["label"], s["text"], s["sample_id"]


def test_collate(batch):
    images = torch.stack([x[0] for x in batch], dim=0)
    labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
    texts = [x[2] for x in batch]
    sample_ids = [x[3] for x in batch]
    return images, labels, texts, sample_ids


# -------------------------
# Main prediction function
# -------------------------
def predict():
    cfg = Cfg()
    device = cfg.device

    os.makedirs(os.path.dirname(cfg.result_csv), exist_ok=True)
    os.makedirs(os.path.dirname(cfg.confusion_matrix_png), exist_ok=True)

    dataset = FiveFrameTestDataset(
        cfg.test_picture_root,
        cfg.test_text_csv,
        img_size=cfg.img_size
    )

    if len(dataset) == 0:
        raise RuntimeError("Test set is empty. Please check test_picture_root path and directory structure.")

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=test_collate
    )

    # ===== Models =====
    vision_encoder = VisionEncoder(
        num_classes=cfg.num_classes,
        n_joints=cfg.n_joints,
        joint_dim=cfg.v_joint_dim
    ).to(device)

    vision_adapter = VisionBackboneAdapter(vision_encoder).to(device)

    text_encoder = ConceptEncoder(
        d_out=cfg.d_model,
        n_joints=cfg.n_joints,
        return_tokens=True,
        project_tokens=True
    ).to(device)

    interaction_attention = InteractionAttention(
        d_model=cfg.d_model,
        n_heads=8,
        d_ff=2048,
        num_layers=2
    ).to(device)

    gcn_classifier = GCNClassifier(
        d_model=cfg.d_model,
        hidden=128,
        num_classes=cfg.num_classes,
        n_joints=cfg.n_joints,
        use_edge_logits=cfg.use_edge_logits,
        edge_blend_alpha=cfg.edge_blend_alpha
    ).to(device)

    v_proj = nn.Linear(cfg.v_joint_dim, cfg.d_model).to(device)

    # ===== Load full weights =====
    if not os.path.exists(cfg.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {cfg.checkpoint_path}")

    ckpt = torch.load(cfg.checkpoint_path, map_location=device)

    required_keys = [
        "vision_adapter_state_dict",
        "text_encoder_state_dict",
        "interaction_attention_state_dict",
        "gcn_state_dict",
        "v_proj_state_dict",
    ]
    for k in required_keys:
        if k not in ckpt:
            raise KeyError(f"Checkpoint missing required key: {k}")

    vision_adapter.load_state_dict(ckpt["vision_adapter_state_dict"])
    text_encoder.load_state_dict(ckpt["text_encoder_state_dict"])
    interaction_attention.load_state_dict(ckpt["interaction_attention_state_dict"])
    gcn_classifier.load_state_dict(ckpt["gcn_state_dict"])
    v_proj.load_state_dict(ckpt["v_proj_state_dict"])

    print(f"Successfully loaded checkpoint: {cfg.checkpoint_path}")
    if "epoch" in ckpt and "val_acc" in ckpt:
        print(f"Checkpoint from epoch={ckpt['epoch']}, val_acc={ckpt['val_acc']:.4f}")

    vision_adapter.eval()
    text_encoder.eval()
    interaction_attention.eval()
    gcn_classifier.eval()
    v_proj.eval()

    A_prior = make_prior_adj(cfg.n_joints, device)

    results = []
    total_correct = 0
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels, texts, sample_ids in loader:
            images = images.to(device)
            labels = labels.to(device)

            # Visual nodes
            v_nodes, v_mask = vision_adapter(images)
            v_nodes = v_proj(v_nodes)

            # Keep consistent with training: use empty text uniformly
            B = images.size(0)
            empty_texts = [""] * B
            t_pack = text_encoder(empty_texts)
            t_tokens = t_pack["token_feats"]
            t_mask = t_pack["key_padding_mask"]

            # Interaction attention
            out = interaction_attention(v_nodes, t_tokens, v_mask=v_mask, t_mask=t_mask)
            fused_all = out["fused_nodes"]
            edge_logits = out.get("edge_logits", None)

            # Align to 9 joints
            if fused_all.size(1) != cfg.n_joints:
                fused_nodes = fused_all[:, -cfg.n_joints:, :]
                if edge_logits is not None and edge_logits.size(1) != cfg.n_joints:
                    edge_logits = edge_logits[:, -cfg.n_joints:, -cfg.n_joints:]
            else:
                fused_nodes = fused_all

            logits = gcn_classifier(fused_nodes, A_prior, edge_logits)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            total_correct += (preds == labels).sum().item()
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

            for i in range(labels.size(0)):
                results.append({
                    "sample_id": sample_ids[i],
                    "true_label": labels[i].item(),
                    "pred_label": preds[i].item(),
                    "prob_class1": probs[i][0].item(),
                    "prob_class2": probs[i][1].item(),
                    "prob_class3": probs[i][2].item(),
                    "prob_class4": probs[i][3].item(),
                    "text_in_csv": texts[i],          # Original text from CSV, kept for reference
                    "text_used_in_model": ""          # The model actually uses empty text
                })

    acc = total_correct / max(len(dataset), 1)
    print(f"Test set size: {len(dataset)}, accuracy: {acc:.4f}")

    df = pd.DataFrame(results)
    df.to_csv(cfg.result_csv, index=False, encoding="utf-8-sig")
    print(f"Prediction results saved to {cfg.result_csv}")

    # ===== Plot confusion matrix =====
    labels_name = ["class1", "class2", "class3", "class4"]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels_name,
        yticklabels=labels_name,
        cbar=False,
        annot_kws={"size": 16}
    )
    plt.xlabel("Predicted Class", fontsize=14)
    plt.ylabel("True Class", fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.title("Test Confusion Matrix", fontsize=16)
    plt.tight_layout()
    plt.savefig(cfg.confusion_matrix_png, dpi=300)
    print(f"Confusion matrix saved to {cfg.confusion_matrix_png}")


if __name__ == "__main__":
    predict()