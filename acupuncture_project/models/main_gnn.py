# -*- coding: utf-8 -*-
"""
main_gnn.py

"""

import os
import json
import random
from typing import Optional

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch import nn

import matplotlib.pyplot as plt

# === Project modules ===
from feature_extractor import (
    FiveFrameDataset,
    fiveframe_collate,
    VisionEncoder,
    DATA_ROOT,
)
from concept_encoder import ConceptEncoder
from interaction_attention import InteractionAttention, VisionBackboneAdapter


# -------------------------
# Configuration
# -------------------------
class Cfg:
    img_size = 224
    batch_size = 32
    num_workers = 2
    lr = 1e-4
    weight_decay = 1e-4
    max_epochs = 100
    seed = 42
    val_split = 0.2
    num_classes = 4
    n_joints = 9
    v_joint_dim = 256
    d_model = 512
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = "./outputs"
    ckpt_dir = "./checkpoints"
    use_edge_logits = True
    edge_blend_alpha = 0.5
    save_interval = 10  # Save the highest validation accuracy weight in each segment every 10 epochs


def set_seed(s: int):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
# Save checkpoint
# -------------------------
def build_checkpoint_state(
    epoch: int,
    cfg: Cfg,
    vision_adapter: nn.Module,
    text_encoder: nn.Module,
    interaction_attention: nn.Module,
    gcn_classifier: nn.Module,
    v_proj: nn.Module,
    optimizer: optim.Optimizer,
    val_acc: float,
):
    return {
        "epoch": epoch,
        "val_acc": val_acc,
        "cfg": {
            "img_size": cfg.img_size,
            "batch_size": cfg.batch_size,
            "num_workers": cfg.num_workers,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "max_epochs": cfg.max_epochs,
            "seed": cfg.seed,
            "val_split": cfg.val_split,
            "num_classes": cfg.num_classes,
            "n_joints": cfg.n_joints,
            "v_joint_dim": cfg.v_joint_dim,
            "d_model": cfg.d_model,
            "use_edge_logits": cfg.use_edge_logits,
            "edge_blend_alpha": cfg.edge_blend_alpha,
            "save_interval": cfg.save_interval,
        },
        "vision_adapter_state_dict": vision_adapter.state_dict(),
        "text_encoder_state_dict": text_encoder.state_dict(),
        "interaction_attention_state_dict": interaction_attention.state_dict(),
        "gcn_state_dict": gcn_classifier.state_dict(),
        "v_proj_state_dict": v_proj.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }


# -------------------------
# Main training function
# -------------------------
def train():
    cfg = Cfg()
    set_seed(cfg.seed)

    os.makedirs(cfg.out_dir, exist_ok=True)
    os.makedirs(cfg.ckpt_dir, exist_ok=True)

    # Data
    dataset = FiveFrameDataset(DATA_ROOT, img_size=cfg.img_size)
    n_train = int(len(dataset) * (1 - cfg.val_split))
    n_val = len(dataset) - n_train

    train_data, val_data = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_data,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        collate_fn=fiveframe_collate,
        shuffle=True
    )
    val_loader = DataLoader(
        val_data,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        collate_fn=fiveframe_collate,
        shuffle=False
    )

    # Models
    vision_encoder = VisionEncoder(
        num_classes=cfg.num_classes,
        n_joints=cfg.n_joints,
        joint_dim=cfg.v_joint_dim
    ).to(cfg.device)

    vision_adapter = VisionBackboneAdapter(vision_encoder).to(cfg.device)

    text_encoder = ConceptEncoder(
        d_out=cfg.d_model,
        n_joints=cfg.n_joints,
        return_tokens=True,
        project_tokens=True
    ).to(cfg.device)

    interaction_attention = InteractionAttention(
        d_model=cfg.d_model,
        n_heads=8,
        d_ff=2048,
        num_layers=2
    ).to(cfg.device)

    gcn_classifier = GCNClassifier(
        d_model=cfg.d_model,
        hidden=128,
        num_classes=cfg.num_classes,
        n_joints=cfg.n_joints,
        use_edge_logits=cfg.use_edge_logits,
        edge_blend_alpha=cfg.edge_blend_alpha
    ).to(cfg.device)

    v_proj = nn.Linear(cfg.v_joint_dim, cfg.d_model).to(cfg.device)

    t_proj = nn.Identity().to(cfg.device)

    A_prior = make_prior_adj(cfg.n_joints, cfg.device)

    optimizer = optim.Adam(
        list(vision_adapter.parameters())
        + list(text_encoder.parameters())
        + list(interaction_attention.parameters())
        + list(gcn_classifier.parameters())
        + list(v_proj.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )

    criterion = nn.CrossEntropyLoss()

    # Record losses
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    # Segment saving variables
    segment_best_acc = -1.0
    segment_best_state = None
    segment_start_epoch = 1

    # Global best
    global_best_acc = -1.0
    global_best_state = None

    for epoch in range(1, cfg.max_epochs + 1):
        # ========== Training ==========
        vision_adapter.train()
        text_encoder.train()
        interaction_attention.train()
        gcn_classifier.train()
        v_proj.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in train_loader:
            images = images.to(cfg.device)
            labels = labels.to(cfg.device)

            # Visual nodes
            v_nodes, v_mask = vision_adapter(images)
            v_nodes = v_proj(v_nodes)

            B = images.size(0)
            texts = [""] * B
            t_pack = text_encoder(texts)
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
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            B_cur = images.size(0)
            total_loss += loss.item() * B_cur
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += B_cur

        train_loss = total_loss / max(total_samples, 1)
        train_acc = total_correct / max(total_samples, 1)
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # ========== Validation ==========
        vision_adapter.eval()
        text_encoder.eval()
        interaction_attention.eval()
        gcn_classifier.eval()
        v_proj.eval()

        val_loss_sum = 0.0
        val_correct = 0
        val_samples = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(cfg.device)
                labels = labels.to(cfg.device)

                # Visual nodes
                v_nodes, v_mask = vision_adapter(images)
                v_nodes = v_proj(v_nodes)

                B = images.size(0)
                texts = [""] * B
                t_pack = text_encoder(texts)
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
                loss = criterion(logits, labels)

                B_cur = images.size(0)
                val_loss_sum += loss.item() * B_cur
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_samples += B_cur

        val_loss = val_loss_sum / max(val_samples, 1)
        val_acc = val_correct / max(val_samples, 1)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch}/{cfg.max_epochs} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

        # ========== Update current segment best ==========
        if val_acc > segment_best_acc:
            segment_best_acc = val_acc
            segment_best_state = build_checkpoint_state(
                epoch=epoch,
                cfg=cfg,
                vision_adapter=vision_adapter,
                text_encoder=text_encoder,
                interaction_attention=interaction_attention,
                gcn_classifier=gcn_classifier,
                v_proj=v_proj,
                optimizer=optimizer,
                val_acc=val_acc
            )

        # ========== Update global best ==========
        if val_acc > global_best_acc:
            global_best_acc = val_acc
            global_best_state = build_checkpoint_state(
                epoch=epoch,
                cfg=cfg,
                vision_adapter=vision_adapter,
                text_encoder=text_encoder,
                interaction_attention=interaction_attention,
                gcn_classifier=gcn_classifier,
                v_proj=v_proj,
                optimizer=optimizer,
                val_acc=val_acc
            )

            global_best_path = os.path.join(cfg.ckpt_dir, "vision_best.pth")
            torch.save(global_best_state, global_best_path)

            meta_info = {
                "best_epoch": epoch,
                "best_val_acc": float(val_acc),
                "model_type": "Vision+EmptyText+InteractionAttention+GCN",
                "note": "Text branch structure preserved but input is empty string during training",
                "checkpoint_path": global_best_path
            }
            meta_path = os.path.join(cfg.ckpt_dir, "vision_meta.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta_info, f, ensure_ascii=False, indent=2)

            print(f"Updated global best model: {global_best_path}")
            print(f"Updated global best info: {meta_path}")

        # ========== End of segment, save segment best ==========
        if epoch % cfg.save_interval == 0 or epoch == cfg.max_epochs:
            if segment_best_state is not None:
                save_path = os.path.join(
                    cfg.out_dir,
                    f"best_model_epoch_{segment_start_epoch}_to_{epoch}.pth"
                )
                torch.save(segment_best_state, save_path)
                print(f"Saved segment best weights: {save_path}, segment {segment_start_epoch}-{epoch}, best_val_acc={segment_best_acc:.4f}")
            else:
                print(f"Warning: segment {segment_start_epoch}-{epoch} has no best state to save")

            segment_start_epoch = epoch + 1
            segment_best_acc = -1.0
            segment_best_state = None

    # ===== Plot Loss Curve =====
    step = 5

    epochs = list(range(1, cfg.max_epochs + 1, step))
    train_losses_smooth = train_losses[::step]
    val_losses_smooth = val_losses[::step]

    # Ensure the last point is included
    if epochs[-1] != cfg.max_epochs:
        epochs.append(cfg.max_epochs)
        train_losses_smooth.append(train_losses[-1])
        val_losses_smooth.append(val_losses[-1])

    plt.figure(figsize=(8, 5), facecolor="white")
    ax = plt.gca()
    ax.set_facecolor("white")
    ax.grid(False)

    plt.plot(epochs, train_losses_smooth, label="Train Loss", linewidth=2)
    plt.plot(epochs, val_losses_smooth, label="Val Loss", linewidth=2)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Curve (Vision+Text+Interaction+GCN)")
    plt.legend()
    plt.tight_layout()

    loss_curve_path = os.path.join(cfg.out_dir, "loss_curve.png")
    plt.savefig(loss_curve_path, dpi=300)
    print(f"\nTraining finished, loss curve saved to {loss_curve_path}")

    # ===== Plot Accuracy Curve =====
    epochs = list(range(1, cfg.max_epochs + 1, step))
    train_accs_smooth = train_accs[::step]
    val_accs_smooth = val_accs[::step]

    if epochs[-1] != cfg.max_epochs:
        epochs.append(cfg.max_epochs)
        train_accs_smooth.append(train_accs[-1])
        val_accs_smooth.append(val_accs[-1])

    plt.figure(figsize=(8, 5), facecolor="white")
    ax = plt.gca()
    ax.set_facecolor("white")
    ax.grid(False)

    plt.plot(epochs, train_accs_smooth, label="Train Acc", linewidth=2)
    plt.plot(epochs, val_accs_smooth, label="Val Acc", linewidth=2)

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy Curve")
    plt.legend()
    plt.tight_layout()

    acc_curve_path = os.path.join(cfg.out_dir, "acc_curve.png")
    plt.savefig(acc_curve_path, dpi=300)
    print(f"Accuracy curve saved to {acc_curve_path}")

    # ===== Output final global best info =====
    if global_best_state is not None:
        print(
            f"\nGlobal best model: epoch={global_best_state['epoch']}, "
            f"val_acc={global_best_state['val_acc']:.4f}"
        )
        print(f"Global best weight file: {os.path.join(cfg.ckpt_dir, 'vision_best.pth')}")
        print(f"Global best metadata: {os.path.join(cfg.ckpt_dir, 'vision_meta.json')}")


if __name__ == "__main__":
    train()