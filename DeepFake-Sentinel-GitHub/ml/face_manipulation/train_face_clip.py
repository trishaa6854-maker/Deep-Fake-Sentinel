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
    FaceManifestDataset,
    RandomJPEGCompression,
    evaluate,
    set_seed,
)

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def get_clip_face_transforms(image_size: int = 224, is_train: bool = True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            RandomJPEGCompression(quality_range=(45, 95), p=0.5),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def train():
    set_seed(42)

    MODEL_NAME = "vit_base_patch16_clip_224.openai"
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    EPOCHS = 5
    LR = 1e-3
    MANIFEST_PATH = "datasets/faces_30k/metadata.csv"
    CHECKPOINT_DIR = "ml/checkpoints/face_manipulation"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using device: {device} | AMP dtype: {amp_dtype} | Model: {MODEL_NAME}")

    train_ds = FaceManifestDataset(
        MANIFEST_PATH, split="train", transform=get_clip_face_transforms(IMAGE_SIZE, is_train=True)
    )
    val_ds = FaceManifestDataset(
        MANIFEST_PATH, split="val", transform=get_clip_face_transforms(IMAGE_SIZE, is_train=False)
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True
    )

    print(f"Train faces: {len(train_ds)} | Val faces: {len(val_ds)}")

    # Freeze CLIP backbone; train only the linear classification head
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

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Face CLIP]")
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

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val": val_metrics,
        })

        if val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            ckpt_path = os.path.join(CHECKPOINT_DIR, "clip_vit_b16_faces_best.pt")
            torch.save({
                "model_name": MODEL_NAME,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
            }, ckpt_path)
            print(f"  -> Saved new best checkpoint to {ckpt_path} (AUC: {best_val_auc})")

    log_path = os.path.join(CHECKPOINT_DIR, "clip_vit_b16_faces_history.json")
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nFace CLIP training complete. Metrics saved to {log_path}")


if __name__ == "__main__":
    train()