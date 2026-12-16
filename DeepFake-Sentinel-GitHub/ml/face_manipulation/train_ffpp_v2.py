import os
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import timm
from tqdm import tqdm

from ml.face_manipulation.train_face_detector import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    RandomJPEGCompression,
    evaluate,
    set_seed,
)
from ml.face_manipulation.train_ffpp_effnet import FFPPDataset, evaluate_test_by_method


def get_c23_transforms(image_size: int = 256, is_train: bool = True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            RandomJPEGCompression(quality_range=(65, 95), p=0.25),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def train():
    set_seed(42)

    MODEL_NAME = "tf_efficientnetv2_s.in21k_ft_in1k"
    IMAGE_SIZE = 256
    BATCH_SIZE = 32
    EPOCHS = 10
    LR = 2e-4
    MANIFEST_PATH = "datasets/ffpp_c23_v2/metadata.csv"
    CHECKPOINT_DIR = "ml/checkpoints/face_manipulation"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using device: {device} | AMP dtype: {amp_dtype} | Model: {MODEL_NAME}")

    train_ds = FFPPDataset(MANIFEST_PATH, "train", get_c23_transforms(IMAGE_SIZE, is_train=True))
    val_ds = FFPPDataset(MANIFEST_PATH, "val", get_c23_transforms(IMAGE_SIZE, is_train=False))
    test_ds = FFPPDataset(MANIFEST_PATH, "test", get_c23_transforms(IMAGE_SIZE, is_train=False), return_meta=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=1, drop_rate=0.2).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_val_auc = 0.0
    ckpt_path = os.path.join(CHECKPOINT_DIR, "effnetv2_s_ffpp_v2_best.pt")
    history = []

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [FF++ EffNetV2-S]")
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
                "image_size": IMAGE_SIZE,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
            }, ckpt_path)
            print(f"  -> Saved new best checkpoint to {ckpt_path} (AUC: {best_val_auc})")

    log_path = os.path.join(CHECKPOINT_DIR, "effnetv2_s_ffpp_v2_history.json")
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    evaluate_test_by_method(model, test_loader, device, amp_dtype)


if __name__ == "__main__":
    train()