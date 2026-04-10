import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def make_mask(labelled_bbox, image):
    """Week 7 bbox-to-pixel-mask logic, fixed to use row=y and column=x."""
    x_min, y_min, width, height = [int(v) for v in labelled_bbox]
    mask = np.zeros((image.height, image.width), dtype=np.uint8)
    x_max = min(image.width, x_min + width)
    y_max = min(image.height, y_min + height)
    mask[max(0, y_min):y_max, max(0, x_min):x_max] = 255
    return mask


def make_combined_mask(bboxes, image):
    combined = np.zeros((image.height, image.width), dtype=np.uint8)
    for bbox in bboxes:
        combined = np.maximum(combined, make_mask(bbox, image))
    return Image.fromarray(combined, mode="L")


def write_manifest(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "mask_path"])
        writer.writeheader()
        writer.writerows(rows)


def prepare_huggingface_dataset(output_dir, max_samples=None):
    from datasets import load_dataset

    output_dir = Path(output_dir)
    dataset = load_dataset(
    "keremberke/satellite-building-segmentation",
    name="full",
    trust_remote_code=True,
)


    for split in ["train", "validation", "test"]:
        if split not in dataset:
            continue

        rows = []
        image_dir = output_dir / "images" / split
        mask_dir = output_dir / "masks" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        for index, example in enumerate(dataset[split]):
            if max_samples is not None and index >= max_samples:
                break

            image = example["image"].convert("RGB")
            mask = make_combined_mask(example["objects"]["bbox"], image)

            image_path = image_dir / f"{index:05d}.png"
            mask_path = mask_dir / f"{index:05d}.png"
            image.save(image_path)
            mask.save(mask_path)
            rows.append(
                {
                    "image_path": str(image_path.relative_to(output_dir)),
                    "mask_path": str(mask_path.relative_to(output_dir)),
                }
            )

        write_manifest(output_dir / f"{split}.csv", rows)
        print(f"Wrote {len(rows)} {split} samples to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Create house pixel masks from Week 7 bbox labels.")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()
    prepare_huggingface_dataset(args.output_dir, args.max_samples)


if __name__ == "__main__":
    main()
