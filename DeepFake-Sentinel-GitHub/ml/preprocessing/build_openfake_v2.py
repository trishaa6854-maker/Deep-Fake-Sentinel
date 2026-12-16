import os
import csv
import time
import random
import argparse
from collections import defaultdict

os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from PIL import Image
from datasets import load_dataset


def resize_max_side(img: Image.Image, max_side: int = 512) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / float(max(w, h))
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return img.resize(new_size, Image.Resampling.BICUBIC)


def scan_existing_images(img_dir: str, valid_splits: tuple[str, ...]):
    rows = []
    real_count = 0
    fake_count = 0
    fake_source_counts: dict[str, int] = defaultdict(int)
    max_idx = -1

    if not os.path.isdir(img_dir):
        return rows, real_count, fake_count, fake_source_counts, max_idx

    for fname in sorted(os.listdir(img_dir)):
        if not fname.lower().endswith(".jpg"):
            continue
        parts = fname[:-4].split("_")
        if len(parts) < 4:
            continue
        split_name, raw_label = parts[0], parts[1]
        if split_name not in valid_splits or raw_label not in ("real", "fake"):
            continue
        try:
            idx_val = int(parts[-1])
            if idx_val > max_idx:
                max_idx = idx_val
        except ValueError:
            pass
        source = "_".join(parts[2:-1])
        is_fake = raw_label == "fake"
        save_path = os.path.join(img_dir, fname)
        rows.append([save_path, 1 if is_fake else 0, source, split_name])
        if is_fake:
            fake_count += 1
            fake_source_counts[source] += 1
        else:
            real_count += 1

    return rows, real_count, fake_count, fake_source_counts, max_idx


def collect_balanced_split(
    dataset_name: str,
    config_name: str,
    hf_split: str,
    target_per_class: int,
    max_per_fake_source: int,
    img_dir: str,
    out_split_names: tuple[str, ...],
    val_ratio: float = 0.10,
    seed: int = 42,
    max_retries: int = 15,
) -> list[list]:
    rng = random.Random(seed)
    rows, real_count, fake_count, fake_source_counts, max_idx = scan_existing_images(img_dir, out_split_names)
    total_target = target_per_class * 2
    resume_offset = max_idx + 1
    retries = 0

    print(f"\n[{config_name}:{hf_split}] Connecting (existing: {real_count + fake_count}/{total_target})...", flush=True)

    while real_count < target_per_class or fake_count < target_per_class:
        try:
            try:
                stream = load_dataset(dataset_name, config_name, split=hf_split, streaming=True, batch_size=64)
            except TypeError:
                stream = load_dataset(dataset_name, config_name, split=hf_split, streaming=True)

            if resume_offset > 0:
                stream = stream.skip(resume_offset)

            print(f"[{config_name}:{hf_split}] Connected. Downloading first 64-row Arrow batch...", flush=True)

            for item in stream:
                current_idx = resume_offset
                resume_offset += 1

                if real_count >= target_per_class and fake_count >= target_per_class:
                    break

                raw_label = str(item.get("label", "")).strip().lower()
                if raw_label not in ("real", "fake"):
                    continue

                is_fake = raw_label == "fake"
                if is_fake and fake_count >= target_per_class:
                    continue
                if not is_fake and real_count >= target_per_class:
                    continue

                source = str(item.get("model") or raw_label).strip().replace("/", "_")
                if is_fake and fake_source_counts[source] >= max_per_fake_source:
                    continue

                pil_img = item.get("image")
                if pil_img is None:
                    continue

                try:
                    rgb = resize_max_side(pil_img.convert("RGB"), max_side=512)
                except Exception:
                    continue

                if len(out_split_names) == 2:
                    assigned_split = out_split_names[1] if rng.random() < val_ratio else out_split_names[0]
                else:
                    assigned_split = out_split_names[0]

                label_int = 1 if is_fake else 0
                fname = f"{assigned_split}_{raw_label}_{source}_{current_idx:07d}.jpg"
                save_path = os.path.join(img_dir, fname)
                if not os.path.exists(save_path):
                    rgb.save(save_path, format="JPEG", quality=94)

                rows.append([save_path, label_int, source, assigned_split])
                if is_fake:
                    fake_source_counts[source] += 1
                    fake_count += 1
                else:
                    real_count += 1

                saved_now = real_count + fake_count
                if saved_now == 1 or (saved_now <= 100 and saved_now % 10 == 0) or saved_now % 100 == 0 or saved_now == total_target:
                    print(
                        f"[{config_name}:{hf_split}] Saved {saved_now}/{total_target} "
                        f"(Real: {real_count}, Fake: {fake_count})",
                        flush=True,
                    )
                retries = 0

            break

        except KeyboardInterrupt:
            raise
        except Exception as e:
            retries += 1
            if retries > max_retries:
                raise RuntimeError(f"Aborted after {max_retries} network retries: {e}") from e
            print(f"[Network blip] {type(e).__name__}: retrying in 15s ({retries}/{max_retries})...", flush=True)
            time.sleep(15)

    return rows


def main():
    parser = argparse.ArgumentParser(description="Build 31K generator-balanced OpenFake dataset.")
    parser.add_argument("--dataset", default="ComplexDataLab/OpenFake")
    parser.add_argument("--config", default="core")
    parser.add_argument("--out-dir", default="datasets/openfake_30k")
    parser.add_argument("--train-per-class", type=int, default=13500)
    parser.add_argument("--test-per-class", type=int, default=2000)
    parser.add_argument("--max-per-fake-source", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "metadata.csv")

    train_val_rows = collect_balanced_split(
        dataset_name=args.dataset,
        config_name=args.config,
        hf_split="train",
        target_per_class=args.train_per_class,
        max_per_fake_source=args.max_per_fake_source,
        img_dir=img_dir,
        out_split_names=("train", "val"),
        val_ratio=0.10,
        seed=args.seed,
    )

    test_rows = collect_balanced_split(
        dataset_name=args.dataset,
        config_name=args.config,
        hf_split="test",
        target_per_class=args.test_per_class,
        max_per_fake_source=max(200, args.max_per_fake_source // 4),
        img_dir=img_dir,
        out_split_names=("test",),
        seed=args.seed + 1,
    )

    all_rows = train_val_rows + test_rows
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label", "source", "split"])
        writer.writerows(all_rows)

    for s in ("train", "val", "test"):
        r_cnt = sum(1 for r in all_rows if r[3] == s and r[1] == 0)
        f_cnt = sum(1 for r in all_rows if r[3] == s and r[1] == 1)
        print(f"Split [{s:5s}] -> Real: {r_cnt} | Fake: {f_cnt} | Total: {r_cnt + f_cnt}")

    print(f"\nManifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
