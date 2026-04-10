import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from house_segmentation.dataset import HouseMaskDataset
from house_segmentation.metrics import dice_score, iou_score
from house_segmentation.model import SmallUNet


def evaluate(model, loader, loss_fn):
    model.eval()
    losses, ious, dices = [], [], []
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images)
            losses.append(loss_fn(logits, masks).item())
            ious.append(iou_score(logits, masks))
            dices.append(dice_score(logits, masks))
    return sum(losses) / len(losses), sum(ious) / len(ious), sum(dices) / len(dices)


def main():
    parser = argparse.ArgumentParser(description="Train a minimal UNet for aerial house segmentation.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--output", default="artifacts/models/house_unet.pt")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train_loader = DataLoader(
        HouseMaskDataset(data_dir / "train.csv", args.image_size),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        HouseMaskDataset(data_dir / "validation.csv", args.image_size),
        batch_size=args.batch_size,
    )

    model = SmallUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    history = {"train_loss": [], "val_loss": [], "val_iou": [], "val_dice": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, masks in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_loss, val_iou, val_dice = evaluate(model, val_loader, loss_fn)
        history["train_loss"].append(avg_loss)
        history["val_loss"].append(val_loss)
        history["val_iou"].append(val_iou)
        history["val_dice"].append(val_dice)
        print(
            f"epoch={epoch} loss={avg_loss:.4f} val_loss={val_loss:.4f} "
            f"val_iou={val_iou:.4f} val_dice={val_dice:.4f}"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "history": history}, output)

    metrics_dir = Path("artifacts/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.plot(history["val_iou"], label="val_iou")
    plt.plot(history["val_dice"], label="val_dice")
    plt.legend()
    plt.savefig(metrics_dir / "training_curves.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
