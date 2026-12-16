import os
import csv
import json
import time
import math
import random
import argparse
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm


MODEL_NAME = "vit_base_patch16_clip_224.openai"
IMAGE_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def seed_everything(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_roc_auc(y_true: list[int], y_score: list[float]) -> float:
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    paired = sorted(zip(y_score, y_true), key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if paired[k][1] == 1:
                rank_sum += avg_rank
        i = j

    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


class OpenFakeDataset(Dataset):
    def __init__(self, rows: list[dict], transform=None):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(row["filepath"]) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return rgb, label, row["source"]


def build_clip_vit_b16(unfreeze_blocks: int = 4):
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=1)

    for param in model.parameters():
        param.requires_grad = False

    if hasattr(model, "blocks") and unfreeze_blocks > 0:
        for block in model.blocks[-unfreeze_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    for attr in ("norm", "fc_norm", "head"):
        module = getattr(model, attr, None)
        if module is not None:
            for param in module.parameters():
                param.requires_grad = True

    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype, threshold: float = 0.5):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_samples = 0

    all_labels: list[int] = []
    all_probs: list[float] = []
    per_source_correct: dict[str, int] = defaultdict(int)
    per_source_total: dict[str, int] = defaultdict(int)

    for images, labels, sources in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(images).squeeze(-1)
            loss = criterion(logits, labels)

        probs = torch.sigmoid(logits).float().cpu().tolist()
        targets = labels.int().cpu().tolist()

        batch_size = len(targets)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        for p, t, src in zip(probs, targets, sources):
            all_probs.append(p)
            all_labels.append(t)
            pred = 1 if p >= threshold else 0
            per_source_total[src] += 1
            if pred == t:
                per_source_correct[src] += 1

    auc = compute_roc_auc(all_labels, all_probs)
    correct = sum(1 for p, t in zip(all_probs, all_labels) if (1 if p >= threshold else 0) == t)
    acc = correct / max(1, total_samples)

    real_indices = [i for i, t in enumerate(all_labels) if t == 0]
    real_fp = sum(1 for i in real_indices if all_probs[i] >= threshold)
    real_fpr = real_fp / max(1, len(real_indices))

    source_acc = {
        src: round(per_source_correct[src] / max(1, per_source_total[src]), 4)
        for src in sorted(per_source_total.keys())
    }

    return {
        "loss": round(total_loss / max(1, total_samples), 4),
        "roc_auc": round(auc, 4),
        "accuracy": round(acc, 4),
        "real_fpr": round(real_fpr, 4),
        "per_source_accuracy": source_acc,
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune CLIP ViT-B/16 v2 on OpenFake 31K.")
    parser.add_argument("--manifest", default="datasets/openfake_30k/metadata.csv")
    parser.add_argument("--out-dir", default="ml/checkpoints/image_detection")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = torch.float32

    print(f"Device: {device} | AMP dtype: {amp_dtype} | Model: {MODEL_NAME}", flush=True)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    with open(args.manifest, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if os.path.exists(row["filepath"]) and row["split"] in splits:
                splits[row["split"]].append(row)

    print(
        f"Loaded manifest -> Train: {len(splits['train'])} | "
        f"Val: {len(splits['val'])} | Test: {len(splits['test'])}",
        flush=True,
    )

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])

    train_loader = DataLoader(
        OpenFakeDataset(splits["train"], transform=train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        OpenFakeDataset(splits["val"], transform=eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        OpenFakeDataset(splits["test"], transform=eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_clip_vit_b16(unfreeze_blocks=args.unfreeze_blocks).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable_params:,} / {total_params:,}", flush=True)

    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("head."):
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    best_auc = -1.0
    best_ckpt_path = os.path.join(args.out_dir, "clip_vit_b16_v2_best.pt")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        seen = 0

        for step_idx, (images, labels, _) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(images).squeeze(-1)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = labels.size(0)
            running_loss += loss.item() * bs
            seen += bs

            if step_idx % 50 == 0 or step_idx == len(train_loader):
                print(
                    f"Epoch {epoch}/{args.epochs} [CLIP ViT-B/16 v2] "
                    f"Step {step_idx}/{len(train_loader)} | Train Loss: {running_loss / seen:.4f}",
                    flush=True,
                )

        val_metrics = evaluate(model, val_loader, device, amp_dtype)
        elapsed = time.time() - t0
        history.append({
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, seen), 4),
            "val": val_metrics,
            "seconds": round(elapsed, 1),
        })

        print(
            f"--> Epoch {epoch}/{args.epochs} finished in {elapsed:.1f}s | "
            f"Val AUC: {val_metrics['roc_auc']:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Real FPR: {val_metrics['real_fpr']:.4f}",
            flush=True,
        )

        if val_metrics["roc_auc"] > best_auc:
            best_auc = val_metrics["roc_auc"]
            torch.save(
                {
                    "model_name": MODEL_NAME,
                    "image_size": IMAGE_SIZE,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                },
                best_ckpt_path,
            )
            print(f"    Saved new best checkpoint -> {best_ckpt_path} (Val AUC: {best_auc:.4f})", flush=True)

    print("\nEvaluating best checkpoint on unseen test split...", flush=True)
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device, amp_dtype)

    print(
        f"\n[Unseen Test Split] ROC-AUC: {test_metrics['roc_auc']:.4f} | "
        f"Accuracy: {test_metrics['accuracy']:.4f} | Real FPR: {test_metrics['real_fpr']:.4f}",
        flush=True,
    )
    print("Per-Generator Test Accuracy:", flush=True)
    for src, acc in test_metrics["per_source_accuracy"].items():
        print(f"  - {src:28s}: {acc * 100:.2f}%", flush=True)

    history_path = os.path.join(args.out_dir, "clip_vit_b16_v2_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({"history": history, "test_metrics": test_metrics}, f, indent=2)
    print(f"\nSaved training history to: {history_path}", flush=True)


if __name__ == "__main__":
    main()
