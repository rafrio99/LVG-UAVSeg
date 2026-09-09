from pathlib import Path
import csv
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF


class SemanticDroneDataset(Dataset):
    def __init__(
        self,
        dataset_root,
        split_file,
        image_size=512,
        augment=False,
        ignore_index=255,
    ):
        self.root = Path(dataset_root)
        self.image_dir = self.root / "images"
        self.mask_dir = self.root / "gt" / "semantic" / "label_images"
        self.class_csv = self.root / "gt" / "semantic" / "class_dict.csv"

        self.sample_ids = [
            line.strip()
            for line in Path(split_file).read_text().splitlines()
            if line.strip()
        ]

        self.image_size = int(image_size)
        self.augment = bool(augment)
        self.ignore_index = int(ignore_index)

        self.class_names, self.rgb_values = self._load_classes()
        self.rgb_lut = self._build_rgb_lut()

        self.color_jitter = ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05,
        )

    def _load_classes(self):
        class_names = []
        rgb_values = []

        with self.class_csv.open("r", newline="") as file:
            reader = csv.DictReader(file, skipinitialspace=True)
            for row in reader:
                class_names.append(row["name"].strip())
                rgb_values.append(
                    (
                        int(row["r"]),
                        int(row["g"]),
                        int(row["b"]),
                    )
                )

        return class_names, rgb_values

    def _build_rgb_lut(self):
        lut = np.full(256 ** 3, self.ignore_index, dtype=np.uint8)

        for class_id, (r, g, b) in enumerate(self.rgb_values):
            colour_key = (r << 16) + (g << 8) + b
            lut[colour_key] = class_id

        return lut

    def _rgb_mask_to_class_ids(self, mask):
        mask_array = np.asarray(mask, dtype=np.uint8)

        colour_keys = (
            mask_array[:, :, 0].astype(np.int32) * 65536
            + mask_array[:, :, 1].astype(np.int32) * 256
            + mask_array[:, :, 2].astype(np.int32)
        )

        return self.rgb_lut[colour_keys]

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]

        image_path = self.image_dir / f"{sample_id}.jpg"
        mask_path = self.mask_dir / f"{sample_id}.png"

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("RGB")

        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR,
        )
        mask = mask.resize(
            (self.image_size, self.image_size),
            Image.Resampling.NEAREST,
        )

        if self.augment and random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        if self.augment:
            image = self.color_jitter(image)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(
            image_tensor,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        mask_ids = self._rgb_mask_to_class_ids(mask)
        mask_tensor = torch.from_numpy(mask_ids.astype(np.int64))

        return {
            "pixel_values": image_tensor,
            "labels": mask_tensor,
            "sample_id": sample_id,
        }


if __name__ == "__main__":
    dataset = SemanticDroneDataset(
        dataset_root="dataset/raw/semantic_drone_dataset/training_set",
        split_file="dataset/splits/train.txt",
        image_size=512,
        augment=True,
    )

    sample = dataset[0]

    print("Dataset samples:", len(dataset))
    print("Classes:", len(dataset.class_names))
    print("Image tensor:", tuple(sample["pixel_values"].shape))
    print("Mask tensor:", tuple(sample["labels"].shape))
    print("Mask classes in sample:", torch.unique(sample["labels"]).tolist())
    print("Sample ID:", sample["sample_id"])
