import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_dataset


# Standard ImageNet statistics expected by pretrained timm/torchvision backbones
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(image_size: int = 224, is_train: bool = True):
    """Returns preprocessing transforms for training or evaluation."""
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class TinyGenImageDataset(Dataset):
    """PyTorch Dataset wrapper around a Hugging Face Tiny-GenImage split."""

    def __init__(self, hf_dataset, transform=None):
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        # Force RGB to prevent crashes on grayscale (1-channel) or RGBA (4-channel) images
        image = sample["image"].convert("RGB")
        label = int(sample["label"])  # 0 = real, 1 = fake (verify in test output)

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)


def build_dataloaders(
    batch_size: int = 8,
    image_size: int = 224,
    holdout_generator: str | None = None,
    num_workers: int = 2,
):
    """
    Loads Tiny-GenImage and returns train, val, and optional unseen-generator test loaders.
    """
    raw_ds = load_dataset("TheKernel01/Tiny-GenImage")
    train_hf = raw_ds["train"]
    val_hf = raw_ds["validation"] if "validation" in raw_ds else raw_ds["test"]

    unseen_loader = None

    # Optional: hold out one generator completely for cross-generator testing
    if holdout_generator and "generator" in train_hf.column_names:
        gen_feature = train_hf.features["generator"]
        # Handle both ClassLabel (int) and string columns safely
        if hasattr(gen_feature, "str2int"):
            holdout_id = gen_feature.str2int(holdout_generator)
            train_hf = train_hf.filter(lambda x: x["generator"] != holdout_id)
            unseen_hf = val_hf.filter(lambda x: x["generator"] == holdout_id)
            val_hf = val_hf.filter(lambda x: x["generator"] != holdout_id)
        else:
            train_hf = train_hf.filter(lambda x: x["generator"] != holdout_generator)
            unseen_hf = val_hf.filter(lambda x: x["generator"] == holdout_generator)
            val_hf = val_hf.filter(lambda x: x["generator"] != holdout_generator)

        unseen_ds = TinyGenImageDataset(unseen_hf, transform=get_transforms(image_size, is_train=False))
        unseen_loader = DataLoader(
            unseen_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
        )

    train_ds = TinyGenImageDataset(train_hf, transform=get_transforms(image_size, is_train=True))
    val_ds = TinyGenImageDataset(val_hf, transform=get_transforms(image_size, is_train=False))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, unseen_loader


if __name__ == "__main__":
    print("Loading Tiny-GenImage and inspecting schema...")
    ds = load_dataset("TheKernel01/Tiny-GenImage")
    print("Splits:", list(ds.keys()))
    print("Columns:", ds["train"].column_names)
    print("Label feature:", ds["train"].features["label"])
    if "generator" in ds["train"].column_names:
        print("Generator feature:", ds["train"].features["generator"])

    train_loader, val_loader, _ = build_dataloaders(batch_size=8, num_workers=0)
    images, labels = next(iter(train_loader))

    print("\n--- Batch Sanity Check ---")
    print("Image batch shape:", images.shape)   # Expected: [8, 3, 224, 224]
    print("Image dtype:      ", images.dtype)   # Expected: torch.float32
    print("Labels batch:     ", labels)         # Expected: 8 values of 0.0 or 1.0
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")