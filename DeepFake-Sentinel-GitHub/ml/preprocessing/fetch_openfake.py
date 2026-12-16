import os
import csv
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm


def parse_label(raw_label) -> int | None:
    """Normalizes string or integer labels to 0 (real) or 1 (fake)."""
    if isinstance(raw_label, int):
        return raw_label if raw_label in (0, 1) else None
    if isinstance(raw_label, str):
        val = raw_label.strip().lower()
        if val in ("real", "0", "authentic", "human"):
            return 0
        if val in ("fake", "1", "ai", "generated", "synthetic"):
            return 1
    return None


def fetch_openfake_subset(
    target_per_class: int = 2500,
    max_size: int = 512,
    output_dir: str = "datasets/openfake_5k",
):
    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, "metadata.csv")

    print("Connecting to ComplexDataLab/OpenFake in streaming mode...")
    stream = load_dataset("ComplexDataLab/OpenFake", "core", split="train", streaming=True)

    counts = {0: 0, 1: 0}  # 0 = real, 1 = fake
    total_target = target_per_class * 2
    records = []
    schema_printed = False

    pbar = tqdm(total=total_target, desc="Saving balanced 5K subset")

    for sample in stream:
        if not schema_printed:
            print("\nDetected columns:", list(sample.keys()))
            schema_printed = True

        # 1. Extract image
        img = sample.get("image")
        if img is None or not isinstance(img, Image.Image):
            continue

        # 2. Extract and normalize label
        raw_label = sample.get("label")
        label = parse_label(raw_label)
        if label is None or counts[label] >= target_per_class:
            continue

        # 3. Extract generator/model name and strictly exclude Midjourney
        generator = str(
            sample.get("model")
            or sample.get("generator")
            or sample.get("source")
            or ("Real" if label == 0 else "Unknown_AI")
        )
        if "midjourney" in generator.lower():
            continue

        # 4. Resize (preserving aspect ratio, max 512px) and save as RGB JPEG
        try:
            img = img.convert("RGB")
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

            prefix = "real" if label == 0 else "fake"
            filename = f"{prefix}_{counts[label]:04d}.jpg"
            filepath = os.path.join(img_dir, filename)
            img.save(filepath, format="JPEG", quality=90, optimize=True)

            records.append([filepath, label, generator])
            counts[label] += 1
            pbar.update(1)
        except Exception:
            continue

        if counts[0] >= target_per_class and counts[1] >= target_per_class:
            break

    pbar.close()

    # Write manifest CSV
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label", "generator"])
        writer.writerows(records)

    print(f"\nDone! Saved {counts[0]} real and {counts[1]} fake images.")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    fetch_openfake_subset(target_per_class=2500, max_size=512)