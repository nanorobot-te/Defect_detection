from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Iterable, Sequence

import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
from .welding_yolo_dataset import _load_class_names


def _iter_images(folder: Path) -> Iterable[Path]:
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


class WeldingDetectionDataset(Dataset):
    """Torchvision detection dataset backed by the project's YOLO labels."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        augment: bool = False,
    ) -> None:
        if split not in {"train", "val", "valid", "test"}:
            raise ValueError(f"Unsupported split '{split}'.")
        self.root = Path(root)
        split_dir = "valid" if split in {"val", "valid"} else split
        self.image_dir = self.root / split_dir / "images"
        self.label_dir = self.root / split_dir / "labels"
        if not self.image_dir.exists() or not self.label_dir.exists():
            raise FileNotFoundError(f"Missing YOLO split under {self.root}: {split_dir}")
        self.image_paths = sorted(_iter_images(self.image_dir))
        if not self.image_paths:
            raise RuntimeError(f"No images found under {self.image_dir}")
        self.class_names = _load_class_names(self.root)
        self.augment = augment

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def __len__(self) -> int:
        return len(self.image_paths)

    def _read_target(self, image_path: Path, width: int, height: int) -> Dict[str, torch.Tensor]:
        boxes = []
        labels = []
        label_path = self.label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            for line in label_path.read_text().splitlines():
                fields = line.split()
                if len(fields) < 5:
                    continue
                class_id, cx, cy, box_w, box_h = map(float, fields[:5])
                x1 = max(0.0, (cx - box_w / 2.0) * width)
                y1 = max(0.0, (cy - box_h / 2.0) * height)
                x2 = min(float(width), (cx + box_w / 2.0) * width)
                y2 = min(float(height), (cy + box_h / 2.0) * height)
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes.append([x1, y1, x2, y2])
                labels.append(int(class_id) + 1)

        boxes_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels_tensor = torch.tensor(labels, dtype=torch.int64)
        area = (
            (boxes_tensor[:, 2] - boxes_tensor[:, 0])
            * (boxes_tensor[:, 3] - boxes_tensor[:, 1])
        )
        return {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "area": area,
            "iscrowd": torch.zeros(len(labels), dtype=torch.int64),
        }

    def __getitem__(self, idx: int):
        image_path = self.image_paths[idx]
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        width, height = image.size
        target = self._read_target(image_path, width, height)
        target["image_id"] = torch.tensor(idx, dtype=torch.int64)

        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
                boxes = target["boxes"]
                if boxes.numel():
                    old_x1 = boxes[:, 0].clone()
                    boxes[:, 0] = width - boxes[:, 2]
                    boxes[:, 2] = width - old_x1
            if random.random() < 0.3:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
            if random.random() < 0.3:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))

        return TF.to_tensor(image), target


def detection_collate_fn(batch: Sequence[tuple[torch.Tensor, Dict[str, torch.Tensor]]]):
    images, targets = zip(*batch)
    return list(images), list(targets)
