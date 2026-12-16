import os
import csv
import random
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm


def resolve_label_map(stream) -> dict:
    """Reads ClassLabel names from the dataset schema so real=0 and fake=1."""
    label_feat = stream.features.get("label")
    if label_feat is not None and hasattr(label_feat, "names"):
        names = [n.strip().lower() for n in label_feat.names]
        print(f"Dataset label schema: {list(enumerate(names))}")
        mapping = {}
        for idx, name in enumerate(names):
            if "real" in name:
                mapping[idx] = 0
            elif "fake" in name or "deepfake" in name:
                mapping[idx] = 1
        if len(mapping) == 2:
            return mapping
    # Fallback if schema metadata is absent
    return {0: 1, 1: 0}


def fetch_face_subset(
    target_per_class: int = 5000,
    val_ratio: float = 0.2,
    output_dir: str = "datasets/faces_10k",
    seed: int = 42,
):
    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, "metadata.csv")

    print("Connecting to Hemg/deepfake-and-real-images in streaming mode...")
    stream = load_dataset("Hemg/deepfake-and-real-images", split="train", streaming=True)
    label_map = resolve_label_map(stream)
    print(f"Normalized mapping (0=real, 1=fake): {label_map}")

    # Shuffle stream buffer so we get a balanced mix of real and fake immediately
    stream = stream.shuffle(seed=seed, buffer_size=2000)

    counts = {0: 0, 1: 0}
    total_target = target_per_class * 2
    records_by_class = {0: [], 1: []}

    pbar = tqdm(total=total_target, desc="Saving balanced 10K faces")

    for sample in stream:
        raw_label = sample.get("label")
        label = label_map.get(raw_label)
        if label is None or counts[label] >= target_per_class:
            continue

        img = sample.get("image")
        if img is None or not isinstance(img, Image.Image):
            continue

        try:
            img = img.convert("RGB")
            prefix = "real" if label == 0 else "fake"
            filename = f"{prefix}_{counts[label]:04d}.jpg"
            filepath = os.path.join(img_dir, filename)
            img.save(filepath, format="JPEG", quality=92, optimize=True)

            records_by_class[label].append([filepath, label])
            counts[label] += 1
            pbar.update(1)
        except Exception:
            continue

        if counts[0] >= target_per_class and counts[1] >= target_per_class:
            break

    pbar.close()

    # Stratified 80/20 train/val split
    rng = random.Random(seed)
    all_rows = []
    for label, rows in records_by_class.items():
        rng.shuffle(rows)
        val_count = int(len(rows) * val_ratio)
        for i, (fp, lbl) in enumerate(rows):
            split = "val" if i < val_count else "train"
            all_rows.append([fp, lbl, split])

    rng.shuffle(all_rows)

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label", "split"])
        writer.writerows(all_rows)

    train_n = sum(1 for r in all_rows if r[2] == "train")
    val_n = sum(1 for r in all_rows if r[2] == "val")
    print(f"\nDone! Saved {counts[0]} real and {counts[1]} fake faces.")
    print(f"Split -> Train: {train_n} | Val: {val_n}")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    fetch_face_subset(
        target_per_class=15000,
        val_ratio=0.2,
        output_dir="datasets/faces_30k",
    )