"""
Vision module (ViT-based) for 4-class gesture/technique recognition from 5-frame snippets.

✓ 数据路径固定为: G:\\paper\\acupuncture_project\\data\\picture_data
✓ 类别顺序: class1, class2, class3, class4
✓ 加载预训练权重: vit_base_patch32_224.pth
"""
import os
import math
import json
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

import vit_model

# 固定数据路径
DATA_ROOT = r"G:\paper\acupuncture_project\data\picture_data"
# 预训练权重路径
VIT_WEIGHTS = r"G:\paper\acupuncture_project\models\vit_base_patch32_224.pth"

# -----------------------------
# 工具函数
# -----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)) -> List[torch.Tensor]:
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

# -----------------------------
# 数据集
# -----------------------------
class FiveFrameDataset(Dataset):
    def __init__(self, root: str, img_size: int = 224, train: bool = True):
        super().__init__()
        self.root = root
        # 类别顺序 class1-class4
        self.classes = [f"class{i}" for i in range(1, 5)]
        self.class_to_idx = {c: i-1 for i, c in enumerate(self.classes, start=1)}
        self.samples: List[Tuple[str, int]] = []  # (subfolder_path, label)

        for c in self.classes:
            cdir = os.path.join(root, c)
            subfolders = sorted([d for d in os.listdir(cdir) if os.path.isdir(os.path.join(cdir, d))])
            for s in subfolders:
                sdir = os.path.join(cdir, s)
                imgs = sorted([f for f in os.listdir(sdir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
                if len(imgs) == 5:
                    self.samples.append((sdir, self.class_to_idx[c]))
        if len(self.samples) == 0:
            raise RuntimeError(f"No valid sample found under {root}. Check directory structure and image counts.")

        # 变换
        if train:
            self.tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandAugment(num_ops=2, magnitude=7),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sdir, y = self.samples[idx]
        imgs = sorted([f for f in os.listdir(sdir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        frames = []
        for f in imgs:
            img = Image.open(os.path.join(sdir, f)).convert("RGB")
            frames.append(self.tf(img))
        x = torch.stack(frames, dim=0)  # [T=5, 3, H, W]
        return x, y

def fiveframe_collate(batch):
    xs, ys = zip(*batch)
    x = torch.stack(xs, dim=0)  # [B, T, 3, H, W]
    y = torch.tensor(ys, dtype=torch.long)
    return x, y

# -----------------------------
# ViT 特征抽取器
# -----------------------------
class ViTFeatureExtractor(nn.Module):
    def __init__(self, vit: vit_model.VisionTransformer):
        super().__init__()
        self.vit = vit
        self.num_tokens = 2 if getattr(vit, "dist_token", None) is not None else 1

    def forward_tokens(self, x: torch.Tensor):
        vit = self.vit
        x = vit.patch_embed(x)  # [B, L, C]
        B, L, C = x.shape
        cls_token = vit.cls_token.expand(B, -1, -1)
        if self.num_tokens == 1:
            x = torch.cat((cls_token, x), dim=1)
        else:
            x = torch.cat((cls_token, vit.dist_token.expand(B, -1, -1), x), dim=1)
        x = vit.pos_drop(x + vit.pos_embed)
        x = vit.blocks(x)
        x = vit.norm(x)
        if self.num_tokens == 1:
            cls = vit.pre_logits(x[:, 0]) if hasattr(vit, "pre_logits") else x[:, 0]
            tokens = x[:, 1:]
        else:
            cls = x[:, 0]
            tokens = x[:, 2:]
        return cls, tokens

# -----------------------------
# 聚合器/跨模态/视觉编码器
# -----------------------------
class JointAggregator(nn.Module):
    def __init__(self, in_dim: int, n_joints: int = 9, joint_dim: int = 256):
        super().__init__()
        self.q = nn.Parameter(torch.randn(n_joints, in_dim))
        self.k_proj = nn.Linear(in_dim, in_dim, bias=False)
        self.v_proj = nn.Linear(in_dim, in_dim, bias=False)
        self.out = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, joint_dim))
        nn.init.trunc_normal_(self.q, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, S, C = tokens.shape
        K = self.k_proj(tokens)
        V = self.v_proj(tokens)
        q = self.q[None, :, :].expand(B, -1, -1)
        attn = torch.einsum("bqc,bkc->bqk", q, K) / math.sqrt(C)
        attn = attn.softmax(dim=-1)
        agg = torch.einsum("bqk,bkc->bqc", attn, V)
        return self.out(agg)

class VisionEncoder(nn.Module):
    def __init__(self, num_classes: int = 4, n_joints: int = 9, joint_dim: int = 256):
        super().__init__()
        vit = vit_model.vit_base_patch16_224(num_classes=0)  # 主干
        # 加载预训练权重
        if os.path.exists(VIT_WEIGHTS):
            state_dict = torch.load(VIT_WEIGHTS, map_location="cpu")
            vit.load_state_dict(state_dict, strict=False)
            print(f"Loaded pretrained weights from {VIT_WEIGHTS}")
        self.vit = ViTFeatureExtractor(vit)
        embed_dim = vit.embed_dim
        self.temporal_pe = nn.Parameter(torch.zeros(1, 5, 1, embed_dim))
        nn.init.trunc_normal_(self.temporal_pe, std=0.02)
        self.joint_agg = JointAggregator(embed_dim, n_joints, joint_dim)
        self.global_proj = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, joint_dim), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(joint_dim), nn.Linear(joint_dim, num_classes))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, C, H, W = x.shape
        cls_list, tok_list = [], []
        for t in range(T):
            cls, toks = self.vit.forward_tokens(x[:, t])
            toks = toks + self.temporal_pe[:, t, :, :]
            cls_list.append(cls)
            tok_list.append(toks)
        cls_stack = torch.stack(cls_list, dim=1)
        toks_cat = torch.cat(tok_list, dim=1)
        global_v = self.global_proj(cls_stack.mean(dim=1))
        joint_v = self.joint_agg(toks_cat)
        logits = self.head(global_v)
        return {"logits": logits, "global_vision": global_v, "joint_vision": joint_v}

# -----------------------------
# 训练/验证
# -----------------------------
@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 0.05
    img_size: int = 224
    n_joints: int = 9
    joint_dim: int = 256
    num_workers: int = 4
    seed: int = 42
    save_dir: str = "./checkpoints"

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, total_acc = 0.0, 0.0
    ce = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        logits = out["logits"]
        loss = ce(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        acc1 = accuracy(logits, y, topk=(1,))[0]
        total_loss += loss.item() * y.size(0)
        total_acc += acc1.item() * y.size(0) / 100.0
    return total_loss / len(loader.dataset), total_acc / len(loader.dataset)

def evaluate(model, loader, device):
    model.eval()
    total_loss, total_acc = 0.0, 0.0
    ce = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            logits = out["logits"]
            loss = ce(logits, y)
            acc1 = accuracy(logits, y, topk=(1,))[0]
            total_loss += loss.item() * y.size(0)
            total_acc += acc1.item() * y.size(0) / 100.0
    return total_loss / len(loader.dataset), total_acc / len(loader.dataset)

def split_dataset(root: str, img_size: int, batch_size: int, num_workers: int = 4, val_ratio: float = 0.2):
    full = FiveFrameDataset(root, img_size=img_size, train=True)
    n = len(full)
    idx = list(range(n))
    random.shuffle(idx)
    n_val = int(n * val_ratio)
    val_idx = set(idx[:n_val])
    train_samples, val_samples = [], []
    for i in range(n):
        if i in val_idx:
            val_samples.append(full.samples[i])
        else:
            train_samples.append(full.samples[i])
    train_ds = FiveFrameDataset(root, img_size=img_size, train=True)
    val_ds = FiveFrameDataset(root, img_size=img_size, train=False)
    train_ds.samples = train_samples
    val_ds.samples = val_samples
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=True, collate_fn=fiveframe_collate, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=True, collate_fn=fiveframe_collate)
    return train_loader, val_loader, train_ds.classes

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = TrainConfig()
    train_loader, val_loader, classes = split_dataset(DATA_ROOT, cfg.img_size, cfg.batch_size, cfg.num_workers)
    model = VisionEncoder(num_classes=len(classes), n_joints=cfg.n_joints, joint_dim=cfg.joint_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    os.makedirs(cfg.save_dir, exist_ok=True)
    best_acc = 0.0
    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step()
        print(f"Epoch {epoch:03d} | train {train_loss:.4f}/{train_acc:.4f} | val {val_loss:.4f}/{val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            ckpt = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "classes": classes}
            save_path = os.path.join(cfg.save_dir, "vision_best.pth")
            torch.save(ckpt, save_path)
            print(f"Saved best to {save_path} (val_acc={best_acc:.4f})")
    meta = {"n_joints": cfg.n_joints, "joint_dim": cfg.joint_dim, "classes": classes}
    with open(os.path.join(cfg.save_dir, "vision_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
