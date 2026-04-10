import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class HouseMaskDataset(Dataset):
    def __init__(self, manifest_path, image_size=256):
        self.manifest_path = Path(manifest_path)
        self.base_dir = self.manifest_path.parent
        self.image_size = image_size
        with self.manifest_path.open(newline="") as handle:
            self.rows = list(csv.DictReader(handle))

    def __len__(self):
        return len(self.rows)

    def _path(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.base_dir / path

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(self._path(row["image_path"])).convert("RGB")
        mask = Image.open(self._path(row["mask_path"])).convert("L")

        image = image.resize((self.image_size, self.image_size))
        mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        mask_array = (np.asarray(mask, dtype=np.float32) > 127).astype(np.float32)

        image_tensor = torch.from_numpy(image_array.transpose(2, 0, 1))
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        return image_tensor, mask_tensor
