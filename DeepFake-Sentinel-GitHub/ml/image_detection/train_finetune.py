import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
import timm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from tqdm import tqdm

from ml.image_detection.dataset import build_dataloaders


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader, device: torch.device, amp_dtype: torch.dtype):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    all_labels, all_probs = [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).unsqueeze(1)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, labels)

            probs = torch.sigmoid(logits).squeeze(1).float().cpu().numpy()
            total_loss += loss.item() * images.size(0)
            all_probs.extend(probs)
            all_labels.extend(labels.squeeze(1).cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    preds = (all_probs >= 0.5).astype(int)

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, preds, average="binary", zero_division=0
    )
    roc_auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else None

    return {
        "loss": round(avg_loss, 4),
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
    }


def train():
    set_seed(42)

    MODEL_NAME = "efficientnet_b0"
    IMAGE_SIZE = 224
    BATCH_SIZE = 32          # Increased from 8 to stabilize BatchNorm
    EPOCHS = 5
    BACKBONE_LR = 3e-5
    HEAD_LR = 1e-4
    HOLDOUT_GENERATOR = "Midjourney"
    CHECKPOINT_DIR = "ml/checkpoints/image_detection"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using device: {device} | AMP dtype: {amp_dtype} | Batch Size: {BATCH_SIZE}")

    # 1. Data
    train_loader, val_loader, unseen_loader = build_dataloaders(
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        holdout_generator=HOLDOUT_GENERATOR,
        num_workers=2,
    )

    # 2. Unfrozen Model with Differential Learning Rates
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=1).to(device)

    head_params = list(model.get_classifier().parameters())
    head_param_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_param_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": BACKBONE_LR},
            {"params": head_params, "lr": HEAD_LR},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_val_auc = 0.0
    history = []

    # 3. Training Loop
    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Fine-Tune]")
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

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val": val_metrics,
                "unseen_generator": unseen_metrics,
            }
        )

        if val_metrics["roc_auc"] is not None and val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"{MODEL_NAME}_finetuned_best.pt")
            torch.save(
                {
                    "model_name": MODEL_NAME,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "unseen_metrics": unseen_metrics,
                },
                ckpt_path,
            )
            print(f"  -> Saved new best checkpoint to {ckpt_path} (AUC: {best_val_auc})")

    log_path = os.path.join(CHECKPOINT_DIR, f"{MODEL_NAME}_finetuned_history.json")
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nFine-tuning complete. Metrics saved to {log_path}")


if __name__ == "__main__":
    train()