import os
import csv
import json
import time
import random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import timm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from tqdm import tqdm

from ml.image_detection.dataset import build_dataloaders
from ml.image_detection.train_clip import get_clip_transforms, evaluate, set_seed


class LocalCSVDataset(Dataset):
    """Loads locally saved images and binary labels from a metadata.csv manifest."""

    def __init__(self, manifest_path: str, transform=None):
        self.samples = []
        self.transform = transform

        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append((row["filepath"], int(row["label"])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        image = Image.open(filepath).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)


def train():
    set_seed(42)

    MODEL_NAME = "vit_base_patch16_clip_224.openai"
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    EPOCHS = 5
    LR = 1e-3
    HOLDOUT_GENERATOR = "Midjourney"
    OPENFAKE_MANIFEST = "datasets/openfake_5k/metadata.csv"
    CHECKPOINT_DIR = "ml/checkpoints/image_detection"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using device: {device} | AMP dtype: {amp_dtype} | Model: {MODEL_NAME}")

    # 1. Load Tiny-GenImage loaders (Midjourney strictly held out)
    train_loader_base, val_loader, unseen_loader = build_dataloaders(
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        holdout_generator=HOLDOUT_GENERATOR,
        num_workers=2,
    )

    train_tf = get_clip_transforms(IMAGE_SIZE, is_train=True)
    eval_tf = get_clip_transforms(IMAGE_SIZE, is_train=False)

    train_loader_base.dataset.transform = train_tf
    val_loader.dataset.transform = eval_tf
    if unseen_loader:
        unseen_loader.dataset.transform = eval_tf

    # 2. Load OpenFake 5K and concatenate with Tiny-GenImage train split
    openfake_ds = LocalCSVDataset(OPENFAKE_MANIFEST, transform=train_tf)
    combined_train_ds = ConcatDataset([train_loader_base.dataset, openfake_ds])

    train_loader = DataLoader(
        combined_train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    print(
        f"Train samples: {len(combined_train_ds)} "
        f"(Tiny-GenImage: {len(train_loader_base.dataset)} + OpenFake: {len(openfake_ds)}) | "
        f"Val samples: {len(val_loader.dataset)} | "
        f"Unseen ({HOLDOUT_GENERATOR}): {len(unseen_loader.dataset) if unseen_loader else 0}"
    )

    # 3. Model, Loss, Optimizer (Frozen CLIP Backbone + Linear Head)
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=1).to(device)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.get_classifier().parameters():
        param.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_val_auc = 0.0
    history = []

    # 4. Training Loop
    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [CLIP Expanded]")
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).unsqueeze(1)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)
        val_metrics = evaluate(model, val_loader, device, amp_dtype)
        unseen_metrics = (
            evaluate(model, unseen_loader, device, amp_dtype) if unseen_loader else None
        )
        elapsed = time.time() - start_time

        print(
            f"\nEpoch {epoch}/{EPOCHS} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']} | Val Acc: {val_metrics['accuracy']} | "
            f"Val F1: {val_metrics['f1']} | Val AUC: {val_metrics['roc_auc']}"
        )
        if unseen_metrics:
            print(
                f"  -> Unseen Generator ({HOLDOUT_GENERATOR}) Fake Detection Rate (Recall): "
                f"{unseen_metrics['recall']}"
            )

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val": val_metrics,
            "unseen_generator": unseen_metrics,
        })

        if val_metrics["roc_auc"] is not None and val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            ckpt_path = os.path.join(CHECKPOINT_DIR, "clip_vit_b16_expanded_best.pt")
            torch.save({
                "model_name": MODEL_NAME,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "unseen_metrics": unseen_metrics,
            }, ckpt_path)
            print(f"  -> Saved new best checkpoint to {ckpt_path} (AUC: {best_val_auc})")

    log_path = os.path.join(CHECKPOINT_DIR, "clip_vit_b16_expanded_history.json")
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nExpanded CLIP training complete. Metrics saved to {log_path}")


if __name__ == "__main__":
    train()