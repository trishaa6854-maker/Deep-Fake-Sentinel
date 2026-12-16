import os
import csv
import json
import time
from collections import defaultdict
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from tqdm import tqdm

from ml.face_manipulation.train_face_detector import (
    get_face_transforms,
    evaluate,
    set_seed,
)


class FFPPDataset(Dataset):
    """Loads train, val, or test split from datasets/ffpp_c23_train/metadata.csv."""

    def __init__(self, manifest_path: str, split: str, transform=None, return_meta: bool = False):
        self.samples = []
        self.transform = transform
        self.return_meta = return_meta

        with open(manifest_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.samples.append((row["filepath"], int(row["label"]), row["method"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label, method = self.samples[idx]
        img = Image.open(filepath).convert("RGB")
        if self.transform:
            img = self.transform(img)
        if self.return_meta:
            return img, torch.tensor(label, dtype=torch.float32), method
        return img, torch.tensor(label, dtype=torch.float32)


@torch.no_grad()
def evaluate_test_by_method(model: nn.Module, loader, device: torch.device, amp_dtype: torch.dtype):
    model.eval()
    all_labels, all_probs, all_methods = [], [], []

    for images, labels, methods in tqdm(loader, desc="Testing [FF++ Unseen Videos]"):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(images)
        probs = torch.sigmoid(logits).squeeze(1).float().cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())
        all_methods.extend(methods)

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0

    print("\n=== Unseen FF++ C23 Test Split Results ===")
    print(f"Accuracy      : {acc:.4f}")
    print(f"Precision     : {prec:.4f}")
    print(f"Recall (Fake) : {rec:.4f}")
    print(f"F1 Score      : {f1:.4f}")
    print(f"ROC-AUC       : {auc:.4f}")
    print(f"Real FPR      : {fpr:.4f} (TN={tn}, FP={fp}, FN={fn}, TP={tp})")

    # Per-method breakdown
    by_method = defaultdict(list)
    for m, yt, yp in zip(all_methods, y_true, y_pred):
        by_method[m].append((yt, yp))

    print("\n--- Per-Method Breakdown ---")
    for method in sorted(by_method.keys()):
        pairs = by_method[method]
        correct = sum(1 for yt, yp in pairs if yt == yp)
        print(f"  {method:20s}: {correct:4d}/{len(pairs):<4d} ({100.0 * correct / len(pairs):5.1f}%)")


def train():
    set_seed(42)

    MODEL_NAME = "efficientnet_b0"
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    EPOCHS = 8
    LR = 3e-4
    MANIFEST_PATH = "datasets/ffpp_c23_train/metadata.csv"
    CHECKPOINT_DIR = "ml/checkpoints/face_manipulation"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using device: {device} | AMP dtype: {amp_dtype} | Model: {MODEL_NAME}")

    train_ds = FFPPDataset(MANIFEST_PATH, "train", get_face_transforms(IMAGE_SIZE, is_train=True))
    val_ds = FFPPDataset(MANIFEST_PATH, "val", get_face_transforms(IMAGE_SIZE, is_train=False))
    test_ds = FFPPDataset(MANIFEST_PATH, "test", get_face_transforms(IMAGE_SIZE, is_train=False), return_meta=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_val_auc = 0.0
    ckpt_path = os.path.join(CHECKPOINT_DIR, "efficientnet_b0_ffpp_best.pt")
    history = []

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [FF++ EffNet-B0]")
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
        elapsed = time.time() - start_time

        print(
            f"\nEpoch {epoch}/{EPOCHS} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']} | Val Acc: {val_metrics['accuracy']} | "
            f"Val F1: {val_metrics['f1']} | Val AUC: {val_metrics['roc_auc']}"
        )

        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val": val_metrics})

        if val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            torch.save({
                "model_name": MODEL_NAME,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
            }, ckpt_path)
            print(f"  -> Saved new best checkpoint to {ckpt_path} (AUC: {best_val_auc})")

    log_path = os.path.join(CHECKPOINT_DIR, "efficientnet_b0_ffpp_history.json")
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)

    # Load best checkpoint and evaluate on unseen test videos
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    evaluate_test_by_method(model, test_loader, device, amp_dtype)


if __name__ == "__main__":
    train()