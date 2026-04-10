import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from house_segmentation.dataset import HouseMaskDataset
from house_segmentation.metrics import dice_score, iou_score
from house_segmentation.model import load_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained house segmentation model.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--model-path", default="artifacts/models/house_unet.pt")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()

    loader = DataLoader(HouseMaskDataset(Path(args.data_dir) / "test.csv", args.image_size), batch_size=1)
    model = load_model(args.model_path)
    ious, dices = [], []
    prediction_dir = Path("artifacts/predictions")
    prediction_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for index, (image, mask) in enumerate(loader):
            logits = model(image)
            ious.append(iou_score(logits, mask))
            dices.append(dice_score(logits, mask))
            pred = (torch.sigmoid(logits)[0, 0].numpy() >= 0.5).astype(float)

            if index < args.samples:
                fig, axes = plt.subplots(1, 3, figsize=(9, 3))
                axes[0].imshow(image[0].permute(1, 2, 0).numpy())
                axes[0].set_title("Image")
                axes[1].imshow(mask[0, 0].numpy(), cmap="gray")
                axes[1].set_title("Ground Truth")
                axes[2].imshow(pred, cmap="gray")
                axes[2].set_title("Prediction")
                for axis in axes:
                    axis.axis("off")
                fig.savefig(prediction_dir / f"prediction_{index}.png", bbox_inches="tight")
                plt.close(fig)

    print(f"test_iou={sum(ious) / len(ious):.4f}")
    print(f"test_dice={sum(dices) / len(dices):.4f}")


if __name__ == "__main__":
    main()
