import io
import os
import csv
import json
import time
import random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from tqdm import tqdm


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RandomJPEGCompression:
    """Simulates social-media re-compression so the CNN doesn't overfit to clean JPEGs."""

    def __init__(self, quality_range=(45, 95), p: float = 0.5):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


def get_face_transforms(image_size: int = 224, is_train: bool = True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            RandomJPEGCompression(quality_range=(45, 95), p=0.5),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class FaceManifestDataset(Dataset):
    """Loads train or val face crops from datasets/faces_30k/metadata.csv."""

    def __init__(self, manifest_path: str, split: str, transform=None):
        self.samples = []
        self.transform = transform

        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] == split:
                    self.samples.append((row["filepath"], int(row["label"])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        img = Image.open(filepath).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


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
    roc_auc = roc_auc_score(all_labels, all_probs)

    return {
        "loss": round(avg_loss, 4),
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
    }


def train():
    set_seed(42)

    MODEL_NAME = "efficientnet_b0"
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    EPOCHS = 5
    LR = 3e-4
    MANIFEST_PATH = "datasets/faces_30k/metadata.csv"
    CHECKPOINT_DIR = "ml/checkpoints/face_manipulation"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using device: {device} | AMP dtype: {amp_dtype} | Model: {MODEL_NAME}")

    train_ds = FaceManifestDataset(
        MANIFEST_PATH, split="train", transform=get_face_transforms(IMAGE_SIZE, is_train=True)
    )
    val_ds = FaceManifestDataset(
        MANIFEST_PATH, split="val", transform=get_face_transforms(IMAGE_SIZE, is_train=False)
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True
    )

    print(f"Train faces: {len(train_ds)} | Val faces: {len(val_ds)}")

    # Full fine-tune of EfficientNet-B0 for local facial manipulation artifacts
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_val_auc = 0.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Face EffNet-B0]")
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
            ckpt_path = os.path.join(CHECKPOINT_DIR, "efficientnet_b0_faces_best.pt")
            torch.save({
                "model_name": MODEL_NAME,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
            }, ckpt_path)
            print(f"  -> Saved new best checkpoint to {ckpt_path} (AUC: {best_val_auc})")

    log_path = os.path.join(CHECKPOINT_DIR, "efficientnet_b0_faces_history.json")
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nFacial manipulation training complete. Metrics saved to {log_path}")


if __name__ == "__main__":
    train()